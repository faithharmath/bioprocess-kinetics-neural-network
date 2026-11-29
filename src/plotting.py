# ======================================================================================================
# Title: Plotting
# File: plotting.py
# Function: Reads the saved CSVs from tables/ and generates all the PNG figures in figures/
# ======================================================================================================


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# Create 2x2 subplot figure of training vs validation loss for the 4 CV folds
def plot_cv_convergence():
    df = pd.read_csv("tables/optimal_cv_losses.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True)
    axes = axes.flatten()

    for fold in range(1, 5):
        ax = axes[fold - 1]
        sub = df[df["fold"] == fold]
        ax.plot(sub["epoch"], sub["loss_train"], label="Training Loss")
        ax.plot(sub["epoch"], sub["loss_valid"], label="Validation Loss")
        ax.set_title(f"Fold {fold}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE Loss (Scaled)")
        ax.legend()
        ax.grid(True, alpha=0.3)

    fig.suptitle("4-Fold Cross-Validation Training and Validation Loss", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("figures/cv_loss_curves.png", dpi=300)
    plt.close()

# Plot distributions of the 3 targets to justify scaling and IQR-based NRMSE
def plot_target_distributions(filepath="datasets/dataset_cell_growth_7factor.csv"):
    raw = pd.read_csv(filepath)
    targets = [
        ("Specific Growth Rate [d^-1]", r"Specific Growth Rate [$\mathrm{d}^{-1}$]"),
        ("Specific Death Rate [d^-1]", r"Specific Death Rate [$\mathrm{d}^{-1}$]"),
        ("Specific Production Rate [pg cell^-1 d^-1]", r"Specific Production Rate [$\mathrm{pg\ cell^{-1}\ d^{-1}}$]"),
    ]
    colors = ["#2b6cb0", "#c53030", "#2f855a"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4))
    for ax, (col, label), color in zip(axes, targets, colors):
        vals = raw[col].values
        iqr = np.percentile(vals, 75) - np.percentile(vals, 25)
        ax.hist(vals, bins=40, color=color, alpha=0.8, edgecolor="white", linewidth=0.5)
        ax.set_title(label, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Value")
        ax.set_ylabel("Sample Count")
        ax.grid(True, axis="y", alpha=0.3)
        stats_text = f"Mean: {vals.mean():.3g}\nIQR: {iqr:.3g}\nMax: {vals.max():.3g}"
        ax.text(
            0.95, 0.92, stats_text,
            transform=ax.transAxes, ha="right", va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85, edgecolor="gray"),
        )

    fig.suptitle("Target Variable Distributions and Scale Differences (n = 25,600)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("figures/target_distributions.png", dpi=300)
    plt.close()

# Combine all 5 sensitivity analysis plots into a single 2x3 figure
def plot_sensitivity(best_params=None):
    df = pd.read_csv("tables/sensitivity_analysis.csv")
    params_order = ["hidden_layers", "activation", "learning_rate", "batch_size", "weight_decay"]
    titles = {
        "hidden_layers": "Hidden Layers Architecture",
        "activation": "Activation Function",
        "learning_rate": "Learning Rate",
        "batch_size": "Batch Size",
        "weight_decay": "Weight Decay",
    }

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()

    for idx, p in enumerate(params_order):
        ax = axes[idx]
        sub = df[df["hyperparameter"] == p].reset_index(drop=True)
        x_pos = np.arange(len(sub))

        ax.errorbar(
            x_pos, sub["mean_nrmse"], yerr=sub["std_nrmse"],
            marker="o", capsize=4, linewidth=2, color="steelblue",
            label="3-Fold CV Mean ± Std",
        )

        # Highlight the optimal baseline setting if provided
        if best_params is not None and p in best_params:
            opt_str = str(best_params[p])
            opt_mask = sub["value"].astype(str) == opt_str
            if opt_mask.any():
                opt_idx = sub[opt_mask].index[0]
                ax.scatter(
                    [opt_idx], [sub.loc[opt_idx, "mean_nrmse"]],
                    color="crimson", s=90, zorder=5, label="Optimal Baseline",
                )

        ax.set_xticks(x_pos)
        ax.set_xticklabels(sub["value"], rotation=20, ha="right")
        ax.set_title(titles[p], fontsize=11, fontweight="bold")
        ax.set_ylabel("Mean NRMSE (IQR)")
        ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=8.5, loc="upper right")

    axes[5].axis("off")  # Hide empty 6th subplot
    fig.suptitle("Hyperparameter Sensitivity Analysis (3-Fold CV)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("figures/sensitivity_combined.png", dpi=300)
    plt.close()

# Side-by-side polynomial degree search and NN vs polynomial regression comparison
def plot_nn_vs_poly():
    poly_deg = pd.read_csv("tables/poly_degree_search.csv")
    nn_df = pd.read_csv("tables/optimal_cv_metrics.csv")
    poly_df = pd.read_csv("tables/poly_baseline_metrics.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # Left: polynomial degree optimization
    axes[0].plot(poly_deg["degree"], poly_deg["mean_nrmse"], marker="o", linewidth=2, color="darkorange")
    axes[0].set_xticks(poly_deg["degree"])
    axes[0].set_title("Polynomial Regression Degree Optimization", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Polynomial Degree")
    axes[0].set_ylabel("Mean NRMSE (4-Fold CV)")
    axes[0].set_ylim(poly_deg["mean_nrmse"].min() - 0.02, poly_deg["mean_nrmse"].max() + 0.035)
    axes[0].grid(True, alpha=0.3)
    for _, r in poly_deg.iterrows():
        axes[0].annotate(
            f"{r['mean_nrmse']:.3f}", (r["degree"], r["mean_nrmse"]),
            textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9,
        )

    # Right: optimal NN vs optimal polynomial regression
    targets = ["Growth Rate", "Death Rate", "Production Rate"]
    x = np.arange(len(targets))
    width = 0.35
    axes[1].bar(
        x - width / 2, nn_df["NRMSE_Mean"], width,
        yerr=nn_df["NRMSE_Std"], capsize=4, label="Neural Network", color="steelblue",
    )
    axes[1].bar(
        x + width / 2, poly_df["NRMSE_Mean"], width,
        yerr=poly_df["NRMSE_Std"], capsize=4, label="Polynomial Regression (Deg 4)", color="darkorange",
    )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(targets)
    axes[1].set_ylabel("Mean NRMSE (4-Fold CV)")
    axes[1].set_title("Neural Network vs. Polynomial Regression", fontsize=11, fontweight="bold")
    axes[1].legend()
    axes[1].grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig("figures/nn_vs_poly_comparison.png", dpi=300)
    plt.close()

# Plot the top 10 hyperparameter combinations by Mean NRMSE
def plot_top_hyperparameters(top_n=10):
    df = pd.read_csv("tables/hyperparameter_search.csv").head(top_n)
    df = df.iloc[::-1]  # Reverse so the best model is at the top

    labels = [
        f"{r['hidden_layers']} | {r['activation']} | lr={r['learning_rate']} | bs={r['batch_size']} | wd={r['weight_decay']}"
        for _, r in df.iterrows()
    ]

    plt.figure(figsize=(10, 5.5))
    plt.barh(labels, df["mean_nrmse"], color="steelblue")
    plt.xlabel("Mean NRMSE (Validation Set)")
    plt.title(f"Top {top_n} Hyperparameter Configurations")

    # Zoom x-axis slightly so small differences between top models are visible
    min_val = df["mean_nrmse"].min()
    max_val = df["mean_nrmse"].max()
    margin = (max_val - min_val) * 0.3 if max_val > min_val else 0.01
    plt.xlim(max(0, min_val - margin), max_val + margin)

    plt.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig("figures/hyperparameter_top10.png", dpi=300)
    plt.close()

# Plot a heatmap of the best Mean NRMSE for each (hidden_layers, activation) pair
def plot_hyperparameter_heatmap():
    df = pd.read_csv("tables/hyperparameter_search.csv")
    pivot = df.pivot_table(
        index="hidden_layers",
        columns="activation",
        values="mean_nrmse",
        aggfunc="min",
    )

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    im = ax.imshow(pivot.values, cmap="viridis_r", aspect="auto")

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)

    # Annotate each cell with its exact Mean NRMSE value
    mid = (pivot.values.min() + pivot.values.max()) / 2
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            text_color = "black" if val < mid else "white"
            ax.text(j, i, f"{val:.4f}", ha="center", va="center", color=text_color, fontsize=10, fontweight="normal")

    fig.colorbar(im, ax=ax, label="Best Mean NRMSE (IQR)")
    ax.set_title("Best Validation Mean NRMSE by Architecture and Activation", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Activation Function")
    ax.set_ylabel("Hidden Layers")
    plt.tight_layout()
    plt.savefig("figures/hyperparameter_heatmap.png", dpi=300)
    plt.close()

# Plot a heatmap of the best Mean NRMSE for each (learning_rate, batch_size) pair
def plot_lr_batch_heatmap():
    df = pd.read_csv("tables/hyperparameter_search.csv")
    pivot = df.pivot_table(
        index="learning_rate",
        columns="batch_size",
        values="mean_nrmse",
        aggfunc="min",
    )

    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    im = ax.imshow(pivot.values, cmap="viridis_r", aspect="auto")

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)

    # Auto-contrast text color so numbers stay readable on both dark and bright cells
    mid = (pivot.values.min() + pivot.values.max()) / 2
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            text_color = "black" if val < mid else "white"
            ax.text(j, i, f"{val:.4f}", ha="center", va="center", color=text_color, fontsize=10, fontweight="normal")

    fig.colorbar(im, ax=ax, label="Best Mean NRMSE (IQR)")
    ax.set_title("Best Validation Mean NRMSE: Learning Rate vs. Batch Size", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Batch Size")
    ax.set_ylabel("Learning Rate")
    plt.tight_layout()
    plt.savefig("figures/hyperparameter_lr_bs_heatmap.png", dpi=300)
    plt.close()