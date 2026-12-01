# Bioprocess Kinetics Neural Network

This project uses PyTorch to build a neural network that predicts mammalian cell culture kinetics from seven bioreactor operating variables: temperature, pH, glucose, glutamine, lactate, ammonia, and viable cell density. Using a dataset of 25,600 samples, the model predicts three outputs at the same time: specific growth rate, specific death rate, and specific production rate. Modeling these rates with traditional equations or polynomial models is difficult because the variables interact in nonlinear ways and the three targets operate on completely different scales. A reliable data-driven model that predicts cell kinetics from reactor conditions is useful for process optimization and control. This repository covers the full workflow, including data preprocessing, hyperparameter tuning, cross-validation, sensitivity analysis, and a comparison against polynomial regression.

## Highlights

- **Built** a modular PyTorch regression pipeline (`main.py`, `src/`) with `StandardScaler` preprocessing and IQR-normalized RMSE evaluation to handle skewed targets with very different numerical scales.
- **Parallelized** a 2,016-combination hyperparameter grid search, 4-fold cross-validation, and 3-fold sensitivity analysis across 17 CPU cores using `joblib`, reducing total runtime to about 53 minutes.
- **Optimized** a compact 835-parameter neural network (`(32, 16)` hidden layers, `sigmoid` activation) that converged smoothly over 200 epochs with best-weight restoration and no overfitting.
- **Compared** the neural network against a degree-optimized Ridge polynomial regression baseline (degrees 1–4), reducing overall mean NRMSE by **5.84%** across all three kinetic targets.
- **Automated** figure and table generation (`tables/`, `figures/`) to produce target distributions, hyperparameter heatmaps, training loss curves, and sensitivity plots directly from saved CSVs.

## Environment

- Python 3.14.7
- joblib 1.5.3
- matplotlib 3.11.0
- numpy 2.5.2
- pandas 3.0.5
- scikit-learn 1.9.0
- torch 2.13.0

## Code Design

Running `main.py` executes the entire modeling pipeline from loading the raw dataset to saving the final figures. The code is split into four files inside `src/`—`data_prep.py`, `model.py`, `experiments.py`, and `plotting.py`—to keep data handling, model training, experiments, and plotting separate and easy to update. All numerical results are saved as CSV files in `tables/`, and all plots are exported to `figures/`.

### Data Loading and Preprocessing (`src/data_prep.py`)

`main.py` starts by calling `load_data()` in `src/data_prep.py` to read `datasets/dataset_cell_growth_7factor.csv` (25,600 rows) and split the 7 input features (`FEATURE_COLS`) from the 3 target rates (`TARGET_COLS`) as `float32` NumPy arrays. Before training each model, `scale_data()` applies `StandardScaler` to both the inputs and targets. The scalers are fit only on the training split and then used to transform the validation split.

This step is needed for two main reasons. First, fitting the scalers strictly on the training data prevents information from the validation set from leaking into the model. Second, as shown in the target distributions below, the three targets are on completely different scales: Specific Death Rate peaks at `0.067 d^-1`, while Specific Production Rate goes up to `58.9 pg cell^-1 d^-1`. Both Growth Rate and Production Rate are also heavily right-skewed with a large number of zero values. Without scaling the targets, the mean squared error (MSE) loss would be almost completely driven by Production Rate. After training, `compute_metrics()` converts predictions back to their original units and calculates both RMSE and Interquartile Range (IQR)-normalized RMSE (`NRMSE = RMSE / IQR`). Dividing by the IQR makes it possible to compare errors fairly across all three targets without extreme outliers skewing the metric.

![Target Variable Distributions](figures/target_distributions.png)

### Neural Network Architecture and Training (`src/model.py`)

The `CellGrowthNN` class in `src/model.py` builds a standard fully connected neural network using `nn.Sequential`. It takes any tuple of hidden layer sizes and an activation function (`sigmoid`, `tanh`, `relu`, or `leakyrelu`), and finishes with a linear 3-unit output layer to predict all three rates together.

`train_single_model()` runs the training loop for a single train/validation split. It sets fixed random seeds (`torch.manual_seed`, `np.random.seed`) for reproducibility, limits PyTorch to one thread (`torch.set_num_threads(1)`) so parallel workers do not compete for CPU resources, loads the scaled training data into a shuffled `DataLoader`, and minimizes MSE loss using `AdamW`. `AdamW` was chosen over standard `Adam` because it keeps weight decay separate from the gradient updates, so the `weight_decay` setting is not scaled by each parameter's gradient history. At each epoch, the function logs training and validation loss and saves a `deepcopy` of the model weights whenever validation loss hits a new low. Once all epochs finish, the best weights are loaded back in before calculating final validation metrics. The `run_cv()` helper wraps this function inside `KFold` cross-validation so every model is evaluated consistently.

### Parallel Experimental Pipeline (`src/experiments.py`)

`main.py` runs four main experiments from `src/experiments.py`, using `joblib.Parallel` (`N_JOBS = 17`) to train multiple models at the same time across CPU cores:

1. **`run_hyperparameter_search()`:** Uses an 80/20 train-test split (`random_state=42`) to test every combination in `param_grid`, sorts them by validation mean NRMSE, and saves the results to `tables/hyperparameter_search.csv`.
2. **`run_optimal_cv()`:** Runs 4-fold cross-validation on the best hyperparameter set, saving per-epoch training and validation losses (`tables/optimal_cv_losses.csv`), target-by-target RMSE and NRMSE summaries (`tables/optimal_cv_metrics.csv`), and the 835 trained weights from the best fold (`tables/best_model_weights.csv`).
3. **`run_sensitivity_analysis()`:** Tests how each hyperparameter affects error by changing one setting at a time around the optimal model using 3-fold CV, saving the results to `tables/sensitivity_analysis.csv`.
4. **`run_polynomial_baseline()`:** Fits Ridge polynomial regression models (`alpha=1.0`, degrees 1 to 4) on the exact same 4-fold CV splits and saves `tables/poly_degree_search.csv` and `tables/poly_baseline_metrics.csv`.

Breaking the pipeline into these four stages makes it straightforward to move from a broad search to cross-validation, sensitivity testing, and baseline comparison in one run.

### Automated Visualization (`src/plotting.py`)

At the end of `main.py`, seven functions in `src/plotting.py` read the CSV files from `tables/` and generate all figures in `figures/`. Keeping plotting separate from training means any figure can be adjusted and regenerated in a few seconds without re-running the 53-minute training script, while making sure every chart matches the saved tables.

## Analysis

### Hyperparameter Optimization

To keep the initial search practical, an 80/20 train-test split was used instead of full cross-validation (`tables/hyperparameter_search.csv`). This made it possible to test **2,016 hyperparameter combinations** in 53 minutes across 17 CPU cores.

The 2,016 combinations were split across five hyperparameters (`7 × 4 × 6 × 4 × 3`) based on how much each one was expected to affect accuracy:

- **`hidden_layers` (7 levels):** `[(16, 16), (32, 16), (32, 32), (64, 32), (64, 64), (32, 32, 16), (128, 64, 32)]`. With 7 inputs and 3 outputs, this covers small two-layer networks up to deeper three-layer networks to see if extra layers or neurons help capture complex kinetic interactions.
- **`activation` (4 levels):** `["relu", "leakyrelu", "tanh", "sigmoid"]`. Includes both piecewise-linear and smooth S-shaped activations to see which works best for continuous biochemical rates.
- **`learning_rate` (6 levels):** `[0.001, 0.002, 0.003, 0.004, 0.005, 0.006]`. Given a finer grid because learning rate has a large impact on how fast and how well `AdamW` converges.
- **`batch_size` (4 levels):** `[32, 64, 96, 128]`. Covers smaller batches with more frequent weight updates (`32`) up to larger, smoother batches (`128`).
- **`weight_decay` (3 levels):** `[0.0, 1e-5, 1e-4]`. Given fewer levels because 25,600 samples is large relative to these small networks, so heavy overfitting was unlikely.

Every model was trained for **200 epochs**. Earlier test runs showed that 150 epochs was slightly too short for all folds to finish improving, while 200 epochs gave every fold enough time to level off cleanly without wasting runtime.

The best hyperparameter set from the 2,016-combination search is:

| Hyperparameter | Optimal Value |
| :--- | :--- |
| `hidden_layers` | `(32, 16)` |
| `activation` | `sigmoid` |
| `learning_rate` | `0.003` |
| `batch_size` | `32` |
| `weight_decay` | `0.0` |

This setup achieved the lowest validation mean NRMSE at **0.3830** (`0.382957`). As shown in the Architecture vs. Activation heatmap below, `sigmoid` beat `relu`, `leakyrelu`, and `tanh` for every single architecture. Because biochemical kinetics (like Monod growth and substrate inhibition) follow smooth, S-shaped curves, `sigmoid` is a natural fit compared to `relu`.

![Architecture vs Activation Heatmap](figures/hyperparameter_heatmap.png)

The Learning Rate vs. Batch Size heatmap shows how those two settings interact: `batch_size = 32` works best at `lr = 0.002–0.003` (`0.3830`), while `batch_size = 64` needs a slightly higher learning rate (`0.005–0.006`) to reach a similar error (`0.3831`).

![Learning Rate vs Batch Size Heatmap](figures/hyperparameter_lr_bs_heatmap.png)

In the top-10 ranking (`figures/hyperparameter_top10.png`), `(32, 16)` with `sigmoid` and `lr = 0.003` takes the top three spots across all three weight decay values, slightly ahead of the deeper `(32, 32, 16)` network (`0.383020`). Picking `(32, 16)` with `weight_decay = 0.0` also keeps the model simple, reaching the lowest error with only **835 trainable parameters** (`tables/best_model_weights.csv`).

![Top 10 Hyperparameter Configurations](figures/hyperparameter_top10.png)

### 4-Fold Cross-Validation of the Optimal Model

To get a reliable measure of how well the optimal `(32, 16)` `sigmoid` network generalizes, it was evaluated with 4-fold cross-validation (`tables/optimal_cv_metrics.csv`, `tables/optimal_cv_losses.csv`):

| Target | RMSE (Mean ± Std) | NRMSE (Mean ± Std) |
| :--- | :--- | :--- |
| **Specific Growth Rate [d^-1]** | `0.02581 ± 0.00017` | `0.3893 ± 0.0052` |
| **Specific Death Rate [d^-1]** | `0.003220 ± 0.000002` | `0.2940 ± 0.0191` |
| **Specific Production Rate [pg cell^-1 d^-1]** | `2.434 ± 0.009` | `0.4588 ± 0.0095` |

Results were very consistent across all four folds, with low standard deviations for every target. Specific Death Rate had the lowest NRMSE (`0.2940`), while Specific Production Rate had the highest (`0.4588`), which makes sense given its strong right skew and large number of zero values.

The 2×2 loss plot (`figures/cv_loss_curves.png`) shows that training finished cleanly within 200 epochs on every fold. Loss drops quickly during the first ~25 epochs and then flattens out with almost no gap between training and validation loss (`0.0024`–`0.0089` at epoch 200). Each fold reached its lowest validation loss between epochs 158 and 191—epoch 182 for Fold 1 (`0.2309`), epoch 190 for Fold 2 (`0.2306`), epoch 191 for Fold 3 (`0.2319`), and epoch 158 for Fold 4 (`0.2287`)—confirming full convergence and no overfitting.

![4-Fold CV Convergence](figures/cv_loss_curves.png)

### Hyperparameter Sensitivity Analysis

Starting from the optimal model as a baseline, each hyperparameter was changed one at a time while keeping the others fixed, evaluated with 3-fold cross-validation (`tables/sensitivity_analysis.csv`, `figures/sensitivity_combined.png`):

![Combined Sensitivity Analysis](figures/sensitivity_combined.png)

- **Hidden Layers (`hidden_layers`):** Comparing two simpler networks (`(16,)`, `(16, 16)`), the optimal `(32, 16)`, and two larger networks (`(32, 32)`, `(64, 32)`) shows a clear jump in accuracy when going from one hidden layer to two. The single-layer `(16,)` model underfits (`0.4072 ± 0.0044`), while `(16, 16)` (`0.3775 ± 0.0036`) and `(32, 16)` (`0.3775 ± 0.0034`) tie for the lowest error. Making the network larger (`(32, 32)` at `0.3777` and `(64, 32)` at `0.3790`) slightly increases error, showing that two small layers are enough for this dataset.
- **Activation Function (`activation`):** `sigmoid` (`0.3775 ± 0.0034`) performed better than `relu` (`0.3796 ± 0.0030`), `leakyrelu` (`0.3796 ± 0.0039`), and `tanh` (`0.3818 ± 0.0045`), confirming that smooth, bounded activations fit these kinetic trends best.
- **Learning Rate (`learning_rate`):** Testing `0.0003, 0.001, 0.003, 0.009, 0.03` creates a clear U-shaped curve. At `0.0003`, the network learns too slowly to finish converging in 200 epochs (`0.3870 ± 0.0043`). Error hits its minimum at `0.003` (`0.3775 ± 0.0034`) and `0.009` (`0.3776 ± 0.0040`), then climbs again at `0.03` (`0.3827 ± 0.0046`) because the step size is too large.
- **Batch Size (`batch_size`):** Testing `8, 16, 32, 64, 128` shows that error barely changes between `8` and `64` (`0.3771`–`0.3775`), with all differences well inside the fold-to-fold standard deviation (`~0.0034`). At `128`, error rises slightly (`0.3783 ± 0.0040`) with more variance across folds. Using `32` gives the same accuracy as `8` or `16` while running much faster.
- **Weight Decay (`weight_decay`):** Testing `0.0` against four higher values (`1e-5, 1e-4, 1e-3, 1e-2`) shows almost no change from `0.0` (`0.3775`) up to `1e-3` (`0.3778`), followed by a clear jump in error at `1e-2` (`0.3829 ± 0.0036`) from over-regularizing the weights. Since `(32, 16)` is already small relative to the dataset size, extra weight decay is not needed.

### Next Steps with More Computational Power

The sensitivity plots suggest that this standard neural network is already close to the accuracy limit for a fixed learning rate and single multi-output setup. With more compute time, it would be more useful to try a few targeted improvements rather than an even finer grid search:

1. **Learning Rate Scheduling:** Adding a scheduler like `ReduceLROnPlateau` or cosine annealing with `AdamW` would let the model take larger steps early in training and smaller steps as it settles near the minimum.
2. **Target Transforms and Separate Models:** Because Specific Growth Rate and Specific Production Rate are right-skewed with many zeros, training three separate single-target networks—or applying a `log(1 + y)` transform and clipping negative predictions to zero (`np.clip(preds, 0, None)`)—could improve Production Rate predictions without hurting Death Rate accuracy.
3. **Full k-Fold CV with Bayesian Optimization:** Replacing the 80/20 grid search with 5-fold cross-validation using a smarter search tool (like Optuna) would reduce split-to-split luck and search continuous hyperparameter ranges more efficiently.

### Comparison to Polynomial Regression Baseline

To see how much value the neural network adds over a simpler model, a Ridge polynomial regression model (`alpha=1.0`) was tested across degrees 1 to 4 on the exact same 4-fold CV splits (`tables/poly_degree_search.csv`, `tables/poly_baseline_metrics.csv`). Validation mean NRMSE dropped steadily with higher degrees: `0.6062` (Degree 1), `0.4934` (Degree 2), `0.4393` (Degree 3), and `0.4043` (Degree 4).

| Target | Optimal NN NRMSE | Poly Reg (Deg 4) NRMSE | NRMSE Reduction |
| :--- | :--- | :--- | :--- |
| **Specific Growth Rate [d^-1]** | `0.3893 ± 0.0052` | `0.4158 ± 0.0050` | **-6.37%** |
| **Specific Death Rate [d^-1]** | `0.2940 ± 0.0191` | `0.2987 ± 0.0182` | **-1.59%** |
| **Specific Production Rate [pg cell^-1 d^-1]** | `0.4588 ± 0.0095` | `0.4984 ± 0.0102` | **-7.93%** |
| **Overall Mean** | **`0.3807`** | **`0.4043`** | **-5.84%** |

![Neural Network vs Polynomial Regression](figures/nn_vs_poly_comparison.png)

The neural network beat the degree-4 polynomial baseline on all three targets, cutting overall mean NRMSE by **5.84%**, with the biggest improvements on the more nonlinear, skewed targets (Specific Production Rate at `-7.93%` and Specific Growth Rate at `-6.37%`). The trade-off is training time: testing all four polynomial degrees took **tenths of a second** (`~0.2 s`), while 4-fold cross-validation of the single optimal neural network took **tens of seconds** (`~23.5 s`), and the full 2,016-combination grid search took **nearly an hour** (`~53 min`) on 17 CPU cores. Polynomial regression is much faster for a quick first baseline, while the compact neural network is worth the extra compute when higher accuracy on nonlinear bioprocess kinetics is the goal.