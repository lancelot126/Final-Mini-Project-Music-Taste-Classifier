"""Finite-difference gradient check for the softmax regression. Run: python -m tests.test_gradients"""
import numpy as np
from src.softmax_regression import SoftmaxRegression

rng = np.random.default_rng(0)
X, y = rng.normal(size=(20, 4)), rng.integers(0, 3, 20)
Y = np.eye(3)[y]
m = SoftmaxRegression(l2=0.1)
m.W, m.b = rng.normal(size=(4, 3)) * 0.1, np.zeros(3)
gW, _ = m._grad(X, Y)
num = np.zeros_like(m.W)
eps = 1e-6
for i in range(4):
    for j in range(3):
        m.W[i, j] += eps; lp = m._loss(X, Y)
        m.W[i, j] -= 2 * eps; lm = m._loss(X, Y)
        m.W[i, j] += eps
        num[i, j] = (lp - lm) / (2 * eps)
err = np.max(np.abs(gW - num))
print("max gradient error:", err)
assert err < 1e-6
print("gradient check passed")
