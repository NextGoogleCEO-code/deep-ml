import numpy as np

def mae(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    if y_true.shape != y_pred.shape:
        raise ValueError("Shapes must be identical")

    if y_true.size == 0:
        raise ValueError("Arrays cannot be empty")

    y_error = np.abs(y_true - y_pred)

    return np.mean(y_error)