# ==================================================================================================
# Title: Model
# File: model.py
# Function: Defines the neural network, the training loop, and the k-fold cross-validation helper
# ==================================================================================================

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import KFold
from copy import deepcopy

from src.data_prep import scale_data, compute_metrics


# Return the requested PyTorch activation layer
def get_activation(name):
    activations = {
        "sigmoid": nn.Sigmoid(),
        "tanh": nn.Tanh(),
        "relu": nn.ReLU(),
        "leakyrelu": nn.LeakyReLU(0.01),
    }
    return activations[name]


# Fully connected neural network with configurable hidden layers and activation
class CellGrowthNN(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_layers, activation="relu"):
        super().__init__()
        layers = []
        in_features = input_dim

        for units in hidden_layers:
            layers.append(nn.Linear(in_features, units))
            layers.append(get_activation(activation))
            in_features = units

        layers.append(nn.Linear(in_features, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# Train one neural network and return loss history plus RMSE/NRMSE on validation set
def train_single_model(X_train, y_train, X_val, y_val, params, epochs=200, seed=42):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)

    X_tr, y_tr, X_va, y_va, _, y_scaler = scale_data(X_train, y_train, X_val, y_val)

    train_ds = TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr))
    train_loader = DataLoader(train_ds, batch_size=params["batch_size"], shuffle=True)

    X_va_t = torch.tensor(X_va)
    y_va_t = torch.tensor(y_va)

    model = CellGrowthNN(
        input_dim=X_train.shape[1],
        output_dim=y_train.shape[1],
        hidden_layers=params["hidden_layers"],
        activation=params["activation"],
    )

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=params["learning_rate"],
        weight_decay=params["weight_decay"],
    )

    train_losses = []
    val_losses = []
    best_val_loss = float("inf")
    best_state = None

    for _ in range(epochs):
        model.train()
        batch_losses = []
        for xb, yb in train_loader:
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())

        train_losses.append(float(np.mean(batch_losses)))

        model.eval()
        with torch.no_grad():
            val_preds = model(X_va_t)
            val_loss = criterion(val_preds, y_va_t).item()
            val_losses.append(float(val_loss))

        # Keep a copy of the weights whenever validation loss improves
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = deepcopy(model.state_dict())

    # Restore best weights before final validation prediction
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        preds_scaled = model(X_va_t).numpy()
    preds_orig = y_scaler.inverse_transform(preds_scaled)

    rmse, nrmse = compute_metrics(y_val, preds_orig)
    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "rmse": rmse,
        "nrmse": nrmse,
        "mean_nrmse": float(np.mean(nrmse)),
        "best_state": best_state,
    }

# Run k-fold cross-validation for a given hyperparameter dictionary
def run_cv(X, y, params, n_splits=3, epochs=150, seed=42):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_results = []

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X)):
        res = train_single_model(
            X[train_idx], y[train_idx],
            X[val_idx], y[val_idx],
            params=params,
            epochs=epochs,
            seed=seed + fold_idx,
        )
        fold_results.append(res)

    return fold_results