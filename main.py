# ==========================================================================================================
# Title: Main Program
# File: main.py
# Function: Runs the entire modelling experimental matrix and produces data (tables/figues)
# ==========================================================================================================

import os
import time
from src.data_prep import load_data
from src.experiments import (
    run_hyperparameter_search,
    run_optimal_cv,
    run_sensitivity_analysis,
    run_polynomial_baseline,
)

from src.plotting import (
    plot_target_distributions,
    plot_cv_convergence,
    plot_sensitivity,
    plot_nn_vs_poly,
    plot_top_hyperparameters,
    plot_hyperparameter_heatmap,
    plot_lr_batch_heatmap,
)

# Settings: set TEST_MODE = True for a quick ~9s check, False for the full run (>40 mins on 17CPU parallelized)
# Note: DO NOT RUN FULL TEST UNTIL READY!!!!!!!

TEST_MODE = False
N_JOBS = 17  # Leaves core free on 18-core CPU so I can still do things on my computer
DATA_PATH = "datasets/dataset_cell_growth_7factor.csv"


def main():
    start_time = time.time()
    os.makedirs("tables", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    sample_size = 2000 if TEST_MODE else None
    epochs = 10 if TEST_MODE else 200

    X, y = load_data(DATA_PATH, sample_size=sample_size)

    # 1. Hyperparameter search
    best_params = run_hyperparameter_search(
        X, y, epochs=epochs, n_jobs=N_JOBS, test_mode=TEST_MODE
    )

    # 2. Optimal model 4-fold CV
    run_optimal_cv(X, y, best_params, epochs=epochs, n_jobs=N_JOBS)

    # 3. Hyperparameter sensitivity analysis (3-fold CV)
    run_sensitivity_analysis(X, y, best_params, epochs=epochs, n_jobs=N_JOBS)

    # 4. Polynomial regression baseline
    run_polynomial_baseline(X, y)

    # 5. Generate all figures from saved CSV tables
    plot_target_distributions(DATA_PATH)
    plot_cv_convergence()
    plot_sensitivity(best_params)
    plot_nn_vs_poly()
    plot_top_hyperparameters()
    plot_hyperparameter_heatmap()
    plot_lr_batch_heatmap()

    # 6. Show time elapsed to run (so I don't have to manually time anymore)
    elapsed = time.time() - start_time
    mins, secs = divmod(elapsed, 60)

    print(f"All experiments and figures completed. Run completed in {int(mins)} min {secs:.1f} sec.")


if __name__ == "__main__":
    main()