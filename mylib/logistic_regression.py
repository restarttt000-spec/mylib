"""Logistic Regression for 0/1 labels (sigmoid + cross-entropy, optional L2)."""
import numpy as np
from base import BaseModel, as_2d, as_1d
from optimizers import gradient_descent
from metrics import accuracy


def sigmoid(z):
    """Squashes any number into a probability between 0 and 1."""
    z = np.clip(z, -500, 500)                  # stops exp() overflowing
    return 1 / (1 + np.exp(-z))


def compute_cost(X, y, w, b, lam=0.0):
    """Cross-entropy: big penalty when confidently wrong."""
    m = X.shape[0]
    f = np.clip(sigmoid(X @ w + b), 1e-15, 1 - 1e-15)     # avoid log(0)
    return -np.mean(y * np.log(f) + (1 - y) * np.log(1 - f)) + lam * np.sum(w ** 2) / (2 * m)


def compute_gradient(X, y, w, b, lam=0.0):
    """Same shape as linear regression; only the prediction f changes."""
    m = X.shape[0]
    error = sigmoid(X @ w + b) - y
    dj_dw = (X.T @ error) / m + lam * w / m
    dj_db = np.sum(error) / m
    return dj_dw, dj_db


class LogisticRegression(BaseModel):
    """Binary classifier. Labels must be 0 and 1."""

    def __init__(self, alpha=0.1, num_iters=1000, lam=0.0,
                 verbose=False, record_every=None, tol=None):
        self.alpha = alpha
        self.num_iters = num_iters
        self.lam = lam
        self.verbose = verbose
        self.record_every = record_every
        self.tol = tol

    def fit(self, X, y):
        X, y = as_2d(X), as_1d(y)
        if not np.all(np.isin(y, [0.0, 1.0])):
            raise ValueError("Labels must be 0 and 1. Convert them first.")
        lam = self.lam
        grad_fn = lambda X, y, w, b: compute_gradient(X, y, w, b, lam)
        cost_fn = lambda X, y, w, b: compute_cost(X, y, w, b, lam)
        self.w, self.b, self.J_history, self.n_iter_ = gradient_descent(
            X, y, np.zeros(X.shape[1]), 0.0, self.alpha, self.num_iters,
            grad_fn, cost_fn, self.verbose, self.record_every, self.tol)
        self.is_fitted_ = True
        return self

    def predict_proba(self, X):
        self._check_fitted()
        return sigmoid(as_2d(X) @ self.w + self.b)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)

    def score(self, X, y):
        """Accuracy."""
        return accuracy(as_1d(y), self.predict(X))
