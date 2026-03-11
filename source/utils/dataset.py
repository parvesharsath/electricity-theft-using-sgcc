import pandas as pd
import numpy as np


def normalize_channel(x):

    mean = np.mean(x, axis=1, keepdims=True)
    std = np.std(x, axis=1, keepdims=True) + 1e-6

    return (x - mean) / std


def create_advanced_multivariate_sgcc(df):

    y = df["FLAG"].values

    X_df = df.drop(columns=["CONS_NO", "FLAG"]).fillna(0)

    consumption = X_df.values.astype(np.float32)

    X_T = X_df.T

    rolling_mean = X_T.rolling(7, min_periods=1).mean().T.values.astype(np.float32)

    rolling_std = (
        X_T.rolling(7, min_periods=1)
        .std()
        .fillna(0)
        .T
        .values
        .astype(np.float32)
    )

    rolling_max_14 = X_T.rolling(14, min_periods=1).max().T.values.astype(np.float32)

    rolling_mean_14 = X_T.rolling(14, min_periods=1).mean().T.values.astype(np.float32)

    load_factor = rolling_mean_14 / (rolling_max_14 + 1e-6)

    zero_mask = (X_df == 0).astype(int).T

    rolling_zeros = (
        zero_mask.rolling(14, min_periods=1)
        .sum()
        .T
        .values
        .astype(np.float32)
    )

    rolling_zeros = rolling_zeros / 14.0

    shifted_week = X_T.shift(7).fillna(0).T.values.astype(np.float32)

    wow_diff = consumption - shifted_week

    # Normalize

    consumption = normalize_channel(consumption)
    rolling_mean = normalize_channel(rolling_mean)
    rolling_std = normalize_channel(rolling_std)
    load_factor = normalize_channel(load_factor)
    rolling_zeros = normalize_channel(rolling_zeros)
    wow_diff = normalize_channel(wow_diff)

    X = np.stack([
        consumption,
        rolling_mean,
        rolling_std,
        load_factor,
        rolling_zeros,
        wow_diff
    ], axis=1)

    print("Final dataset shape:", X.shape)

    return X, y