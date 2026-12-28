import numpy as np

def mini_batch_gd_step(X: np.ndarray, y: np.ndarray, weights: np.ndarray, bias: float, batch_indices: list, lr: float) -> np.ndarray:
    """
    Perform one mini-batch gradient descent update step for linear regression with MSE loss.
    Returns a 1D array of length D+1: updated weights followed by updated bias.
    """
    mini_batch = X[batch_indices]
    m = mini_batch.shape[0]
    y_mini = y[batch_indices]
    e = (mini_batch@weights)+bias-y_mini
    gradient_loss = 2*(mini_batch.T@e)
    gradient_loss = gradient_loss/m
    gradient_bias = 2*np.sum(e)
    gradient_bias = gradient_bias/m
    weights = weights - (lr*gradient_loss)
    bias = bias - (lr*gradient_bias)
    return np.append(weights,bias)