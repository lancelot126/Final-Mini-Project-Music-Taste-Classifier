"""Multinomial logistic regression (softmax) implemented from scratch with NumPy."""
import time

import numpy as np


def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)      # numerical stability
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


class SoftmaxRegression:
    def __init__(self, lr=0.1, epochs=100, batch_size=256, l2=0.0, seed=0):
        """batch_size=None -> full-batch gradient descent; 1 -> pure SGD."""
        self.lr, self.epochs, self.batch_size, self.l2, self.seed = lr, epochs, batch_size, l2, seed

    def _loss(self, X, Y):
        P = softmax(X @ self.W + self.b)
        ce = -np.mean(np.sum(Y * np.log(P + 1e-12), axis=1))
        return ce + 0.5 * self.l2 * np.sum(self.W ** 2)

    def _grad(self, X, Y):
        P = softmax(X @ self.W + self.b)
        G = (P - Y) / len(X)
        return X.T @ G + self.l2 * self.W, G.sum(0)

    def fit(self, X, y, X_val=None, y_val=None, n_classes=None):
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        k = n_classes or int(y.max()) + 1
        Y = np.eye(k)[y]
        self.W, self.b = np.zeros((d, k)), np.zeros(k)
        Yv = np.eye(k)[y_val] if y_val is not None else None
        self.history = {"train_loss": [], "val_loss": [], "time": []}   # "time" = cumulative seconds spent updating
        bs = n if self.batch_size is None else self.batch_size
        elapsed = 0.0
        for _ in range(self.epochs):
            t0 = time.perf_counter()
            perm = rng.permutation(n)
            for s in range(0, n, bs):
                idx = perm[s:s + bs]
                gW, gb = self._grad(X[idx], Y[idx])
                self.W -= self.lr * gW
                self.b -= self.lr * gb
            elapsed += time.perf_counter() - t0
            self.history["time"].append(elapsed)
            self.history["train_loss"].append(self._loss(X, Y))
            if X_val is not None:
                self.history["val_loss"].append(self._loss(X_val, Yv))
        return self

    def predict_proba(self, X):
        return softmax(X @ self.W + self.b)

    def predict(self, X):
        return self.predict_proba(X).argmax(1)
