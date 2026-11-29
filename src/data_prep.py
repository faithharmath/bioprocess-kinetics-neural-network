# ======================================================================================================
# Title: Data Preparation
# File: data_prep.py
# Function: Does the loading the CSV, splitting features/targets, scaling, and calculating RMSE/NRMSE.
# ======================================================================================================

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = [
    "Temperature [C]",
    "pH",
    "Glucose [mM]",
    "Glutamine [mM]",
    "Lactate [mM]",
    "Ammonia [mM]",
    "Viable Cell Density [cells/mL]",
]

TARGET_COLS = [
    "Specific Growth Rate [d^-1]",
    "Specific Death Rate [d^-1]",
    "Specific Production Rate [pg cell^-1 d^-1]",
]


# Load the dataset and return X (features) and y (targets) as numpy arrays
def load_data(filepath, sample_size=None, random_state=42):
    df = pd.read_csv(filepath)
    if sample_size is not None and sample_size < len(df):
        df = df.sample(n=sample_size, random_state=random_state)
    X = df[FEATURE_COLS].values.astype(np.float32)
    y = df[TARGET_COLS].values.astype(np.float32)
    return X, y


# Fit scalers on training data only, then transform train and validation sets
def scale_data(X_train, y_train, X_val, y_val):
    x_scaler = StandardScaler()
    y_scaler = StandardScaler()

    X_train_s = x_scaler.fit_transform(X_train)
    X_val_s = x_scaler.transform(X_val)

    y_train_s = y_scaler.fit_transform(y_train)
    y_val_s = y_scaler.transform(y_val)

    return X_train_s, y_train_s, X_val_s, y_val_s, x_scaler, y_scaler


# Compute RMSE and IQR-normalized NRMSE for each of the 3 targets
def compute_metrics(y_true, y_pred):
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2, axis=0))
    q75 = np.percentile(y_true, 75, axis=0)
    q25 = np.percentile(y_true, 25, axis=0)
    iqr = q75 - q25
    nrmse = rmse / iqr
    return rmse, nrmse