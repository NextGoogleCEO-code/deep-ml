
import numpy as np

def sgd_update(X, y, weights, learning_rate, n_iter):
    n_samples = X.shape[0]

    for i in range(n_iter):
        idx = i % n_samples

        # Prediction for the selected sample
        y_pred = np.dot(X[idx], weights)

        # Per-sample gradient
        gradient = 2 * (y_pred - y[idx]) * X[idx]

        # Update weights
        weights = weights - learning_rate * gradient

    return weights.tolist()
