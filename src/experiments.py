# ==========================================================================================================
# Title: Experiments
# File: experiments.py
# Function: Runs all 4 experiments in parallel using joblib and exports the results to CSV files in tables/
# ==========================================================================================================

import time
import itertools
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge

from src.data_prep import TARGET_COLS, compute_metrics
from src.model import train_single_model, run_cv


# Stage 1: Grid search using train-test split to find optimal hyperparameters
def run_hyperparameter_search(X, y, epochs=150, n_jobs=12, test_mode=False):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    if test_mode:
        param_grid = {
            "hidden_layers": [(32, 32), (64, 64)],
            "activation": ["relu"],
            "learning_rate": [1e-3, 1e-2],
            "batch_size": [64],
            "weight_decay": [0.0, 1e-4],
        }
    else:
        # 7 x 4 x 6 x 4 x 3 = 2016 total combinations
        param_grid = {
            "hidden_layers": [(16,16), (32, 16), (32, 32), (64, 32), (64, 64), (32, 32, 16), (128, 64, 32)],
            "activation": ["relu", "leakyrelu", "tanh", "sigmoid"],
            "learning_rate": [1e-3, 2e-3, 3e-3, 4e-3, 5e-3, 6e-3],
            "batch_size": [32, 64, 96, 128],
            "weight_decay": [0.0, 1e-5, 1e-4],
        }

    keys = list(param_grid.keys())
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*param_grid.values())]
    print(f"Starting hyperparameter search: {len(combos)} combinations...")

    def _eval_combo(params):
        res = train_single_model(X_train, y_train, X_test, y_test, params, epochs=epochs)
        return {
            "hidden_layers": str(params["hidden_layers"]),
            "activation": params["activation"],
            "learning_rate": params["learning_rate"],
            "batch_size": params["batch_size"],
            "weight_decay": params["weight_decay"],
            "mean_nrmse": res["mean_nrmse"],
            "rmse_growth": res["rmse"][0],
            "rmse_death": res["rmse"][1],
            "rmse_prod": res["rmse"][2],
            "nrmse_growth": res["nrmse"][0],
            "nrmse_death": res["nrmse"][1],
            "nrmse_prod": res["nrmse"][2],
            "final_val_loss": res["val_losses"][-1],
        }

    results = Parallel(n_jobs=n_jobs)(delayed(_eval_combo)(p) for p in combos)
    df = pd.DataFrame(results).sort_values("mean_nrmse").reset_index(drop=True)
    df.to_csv("tables/hyperparameter_search.csv", index=False)

    best_row = df.iloc[0]
    best_params = {
        "hidden_layers": eval(best_row["hidden_layers"]),
        "activation": best_row["activation"],
        "learning_rate": float(best_row["learning_rate"]),
        "batch_size": int(best_row["batch_size"]),
        "weight_decay": float(best_row["weight_decay"]),
    }
    print("Best hyperparameters found:", best_params)
    return best_params


# Stage 2: 4-fold cross-validation on the optimal neural network
def run_optimal_cv(X, y, best_params, epochs=150, n_jobs=12):
    print("Running 4-fold CV on optimal model...")
    t0 = time.time()
    kf = KFold(n_splits=4, shuffle=True, random_state=42)
    splits = list(kf.split(X))

    fold_results = Parallel(n_jobs=min(4, n_jobs))(
        delayed(train_single_model)(
            X[tr], y[tr], X[va], y[va], best_params, epochs=epochs, seed=42 + i
        )
        for i, (tr, va) in enumerate(splits)
    )
    elapsed = time.time() - t0

    # Save per-epoch training and validation loss for the 2x2 convergence figure
    loss_rows = []
    for fold_idx, res in enumerate(fold_results, start=1):
        for ep in range(epochs):
            loss_rows.append({
                "fold": fold_idx,
                "epoch": ep + 1,
                "loss_train": res["train_losses"][ep],
                "loss_valid": res["val_losses"][ep],
            })
    pd.DataFrame(loss_rows).to_csv("tables/optimal_cv_losses.csv", index=False)

    # Save mean and std of RMSE and NRMSE for each target
    rmses = np.array([r["rmse"] for r in fold_results])
    nrmses = np.array([r["nrmse"] for r in fold_results])

    summary_rows = []
    for i, target in enumerate(TARGET_COLS):
        summary_rows.append({
            "Target": target,
            "RMSE_Mean": float(np.mean(rmses[:, i])),
            "RMSE_Std": float(np.std(rmses[:, i])),
            "NRMSE_Mean": float(np.mean(nrmses[:, i])),
            "NRMSE_Std": float(np.std(nrmses[:, i])),
        })
    pd.DataFrame(summary_rows).to_csv("tables/optimal_cv_metrics.csv", index=False)
    # Save weights of the best-performing CV fold to CSV
    best_fold = min(fold_results, key=lambda r: r["mean_nrmse"])
    weight_rows = []
    for layer_name, tensor in best_fold["best_state"].items():
        vals = tensor.detach().cpu().numpy().ravel()
        for idx, val in enumerate(vals):
            weight_rows.append({"layer": layer_name, "index": idx, "value": float(val)})
    pd.DataFrame(weight_rows).to_csv("tables/best_model_weights.csv", index=False)
    print(f"4-fold CV finished in {elapsed:.1f} seconds.")
    return elapsed


# Stage 3: One-at-a-time sensitivity analysis using 3-fold CV
def run_sensitivity_analysis(X, y, best_params, epochs=150, n_jobs=12):
    print("Running one-at-a-time hyperparameter sensitivity analysis (3-fold CV)...")

    # Build architectures: 2 less complex, optimal, 2 more complex
    arch_ladder = [
        (8,),
        (16,),
        (16, 16),
        (32, 16),
        (32, 32),
        (64, 32),
        (32, 32, 16),
        (64, 64),
        (128, 64, 32),
        (128, 128, 64),
        (256, 128, 64),
    ]

    opt_arch = best_params["hidden_layers"]
    idx = arch_ladder.index(opt_arch) if opt_arch in arch_ladder else 3
    idx = max(2, min(idx, len(arch_ladder) - 3))
    arch_values = arch_ladder[idx - 2 : idx + 3]

    opt_lr = best_params["learning_rate"]
    raw_lrs = [opt_lr / 10, opt_lr / 3, opt_lr, opt_lr * 3, opt_lr * 10]
    lr_values = [float(f"{v:.2g}") for v in raw_lrs]

    opt_bs = best_params["batch_size"]
    bs_values = [max(4, opt_bs // 4), max(8, opt_bs // 2), opt_bs, opt_bs * 2, opt_bs * 4]
    opt_wd = best_params["weight_decay"]
    if opt_wd == 0.0:
        wd_values = [0.0, 1e-5, 1e-4, 1e-3, 1e-2]
    else:
        wd_values = [0.0, opt_wd / 10, opt_wd, opt_wd * 10, opt_wd * 100]

    experiments = {
        "hidden_layers": arch_values,
        "activation": ["sigmoid", "tanh", "relu", "leakyrelu"],
        "learning_rate": lr_values,
        "batch_size": bs_values,
        "weight_decay": wd_values,
    }

    # Prepare all (param_name, param_value) jobs to run in parallel
    jobs = []
    for param_name, values in experiments.items():
        for val in values:
            p = best_params.copy()
            p[param_name] = val
            jobs.append((param_name, val, p))

    def _eval_sensitivity(param_name, val, params):
        fold_res = run_cv(X, y, params, n_splits=3, epochs=epochs, seed=42)
        rmses = np.array([r["rmse"] for r in fold_res])
        nrmses = np.array([r["nrmse"] for r in fold_res])
        return {
            "hyperparameter": param_name,
            "value": str(val),
            "mean_nrmse": float(np.mean(nrmses)),
            "std_nrmse": float(np.std(np.mean(nrmses, axis=1))),
            "rmse_growth_mean": float(np.mean(rmses[:, 0])),
            "rmse_death_mean": float(np.mean(rmses[:, 1])),
            "rmse_prod_mean": float(np.mean(rmses[:, 2])),
            "nrmse_growth_mean": float(np.mean(nrmses[:, 0])),
            "nrmse_death_mean": float(np.mean(nrmses[:, 1])),
            "nrmse_prod_mean": float(np.mean(nrmses[:, 2])),
        }

    rows = Parallel(n_jobs=n_jobs)(
        delayed(_eval_sensitivity)(name, val, p) for name, val, p in jobs
    )
    pd.DataFrame(rows).to_csv("tables/sensitivity_analysis.csv", index=False)
    print("Sensitivity analysis complete.")


# Stage 4: Optimize a polynomial regression baseline (4-fold CV) for comparison
def run_polynomial_baseline(X, y):
    print("Running polynomial regression baseline (degrees 1 to 4)...")
    t0 = time.time()
    kf = KFold(n_splits=4, shuffle=True, random_state=42)

    degree_rows = []
    best_deg = 1
    best_score = float("inf")
    best_fold_rmses = None
    best_fold_nrmses = None

    for deg in [1, 2, 3, 4]:
        fold_rmses = []
        fold_nrmses = []

        for tr, va in kf.split(X):
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X[tr])
            X_va = scaler.transform(X[va])

            poly = PolynomialFeatures(degree=deg)
            X_tr_p = poly.fit_transform(X_tr)
            X_va_p = poly.transform(X_va)

            model = Ridge(alpha=1.0)
            model.fit(X_tr_p, y[tr])
            preds = model.predict(X_va_p)

            rmse, nrmse = compute_metrics(y[va], preds)
            fold_rmses.append(rmse)
            fold_nrmses.append(nrmse)

        mean_nrmse = float(np.mean(fold_nrmses))
        degree_rows.append({"degree": deg, "mean_nrmse": mean_nrmse})

        if mean_nrmse < best_score:
            best_score = mean_nrmse
            best_deg = deg
            best_fold_rmses = np.array(fold_rmses)
            best_fold_nrmses = np.array(fold_nrmses)

    elapsed = time.time() - t0
    pd.DataFrame(degree_rows).to_csv("tables/poly_degree_search.csv", index=False)

    summary_rows = []
    for i, target in enumerate(TARGET_COLS):
        summary_rows.append({
            "Target": target,
            "Best_Degree": best_deg,
            "RMSE_Mean": float(np.mean(best_fold_rmses[:, i])),
            "RMSE_Std": float(np.std(best_fold_rmses[:, i])),
            "NRMSE_Mean": float(np.mean(best_fold_nrmses[:, i])),
            "NRMSE_Std": float(np.std(best_fold_nrmses[:, i])),
        })
    pd.DataFrame(summary_rows).to_csv("tables/poly_baseline_metrics.csv", index=False)
    print(f"Polynomial baseline finished in {elapsed:.1f} seconds (best degree = {best_deg}).")
    return elapsed