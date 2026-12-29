
import numpy as np

def r_squared(y_true, y_pred):
    y_error = (y_true-y_pred)**2
    regress_error = np.sum(y_error)
    y_mean = np.mean(y_true)
    y_mean_error = (y_pred-y_mean)**2
    mean_error = np.sum(y_mean_error)
    if mean_error==0:
        return 0
    return 1-(regress_error/mean_error)