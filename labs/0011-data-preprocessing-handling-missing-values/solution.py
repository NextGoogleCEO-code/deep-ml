# --- cell 1 ---
import numpy as np

def impute(X: np.ndarray) -> np.ndarray:
    X_clean = X.copy()
    means = np.nanmean(X_clean, axis=0)

    for j in range(X_clean.shape[1]):
        mask = np.isnan(X_clean[:, j])
        X_clean[mask, j] = means[j]

    return X_clean