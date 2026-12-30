# --- cell 1 ---
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

def train(X_train, y_train, X_val, y_val):
    best_model = None
    best_acc = -1

    for C in [0.1, 1, 10, 100]:
        for gamma in ['scale', 'auto', 0.001, 0.01, 0.1]:
            model = SVC(
                kernel='rbf',
                C=C,
                gamma=gamma
            )

            model.fit(X_train, y_train)

            pred = model.predict(X_val)
            acc = accuracy_score(y_val, pred)

            if acc > best_acc:
                best_acc = acc
                best_model = model

    def predict(X):
        return best_model.predict(X).astype(int)

    return predict