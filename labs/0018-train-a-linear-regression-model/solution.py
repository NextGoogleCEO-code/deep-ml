# --- cell 1 ---
import numpy as np

def train(X, y, W, b):
    X_aug = np.column_stack((X, np.ones(X.shape[0])))

    theta = np.linalg.lstsq(X_aug, y, rcond=None)[0]

    W = theta[:-1]
    b = float(theta[-1])

    return W, b