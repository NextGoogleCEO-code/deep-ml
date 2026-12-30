import numpy as np
import numpy as np
import math
def sigmoid(x):
    return 1 / (1 + np.exp(-x))
def predict_logistic(X: np.ndarray, weights: np.ndarray, bias: float) -> np.ndarray:
    
    Z = X@(weights.T)
    probabilities = sigmoid(Z)

    return probabilities
def train_logreg(X: np.ndarray, y: np.ndarray, learning_rate: float, iterations: int) -> tuple[list[float], ...]:
    """
    Gradient-descent training algorithm for logistic regression, optimizing parameters with Binary Cross Entropy loss.
    """
    d = np.shape(X)[1]
    n = np.shape(X)[0]
    X = np.hstack((np.ones((X.shape[0], 1)), X))
    theta = np.zeros(d+1)
    losses = []
    for i in range(iterations):
        prediction = predict_logistic(X,theta,0)
        loss = 0
        for j in range(n):
            log = math.log(prediction[j])
            log_inv = math.log(1-prediction[j])
            loss  = loss+((y[j]*log)+((1-y[j])*log_inv))
        losses.append(-loss)
        theta = theta-(learning_rate*(X.T@(prediction-y)))
    theta = np.round(theta,4)
    losses = np.round(losses,4)
    return (theta,losses)