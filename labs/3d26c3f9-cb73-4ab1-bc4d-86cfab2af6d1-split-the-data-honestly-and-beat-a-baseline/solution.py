# --- cell 1 ---
import numpy as np

def split_and_baseline(X, y, train_frac, val_frac, test_frac, seed):
    n = len(y)

    rng = np.random.default_rng(seed)
    indices = rng.permutation(n)

    n_train = int(n * train_frac)
    n_val = int(n * val_frac)

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train+n_val]
    test_idx = indices[n_train+n_val:]

    # Training data only
    X_train = X[train_idx]
    y_train = y[train_idx]

    # Validation data
    X_val = X[val_idx]
    y_val = y[val_idx]

    # Test data
    X_test = X[test_idx]

    # Mean baseline
    mean_pred = np.mean(y_train)

    # Linear regression with intercept
    X_train_aug = np.column_stack((np.ones(n_train), X_train))
    X_val_aug = np.column_stack((np.ones(len(val_idx)), X_val))
    X_test_aug = np.column_stack((np.ones(len(test_idx)), X_test))

    theta = np.linalg.lstsq(X_train_aug, y_train, rcond=None)[0]

    val_linear = X_val_aug @ theta

    # Select model using validation MAE
    mean_mae = np.mean(np.abs(y_val - mean_pred))
    linear_mae = np.mean(np.abs(y_val - val_linear))

    if linear_mae < mean_mae:
        test_predictions = X_test_aug @ theta
    else:
        test_predictions = np.full(len(test_idx), mean_pred)

    return test_predictions, train_idx, val_idx, test_idx