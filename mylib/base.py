"""Common base class: every model in the library has fit, predict and score."""
import numpy as np


def as_2d(X):
    """Any array / DataFrame -> float array of shape (m, n)."""
    X = np.asarray(X, dtype=float)
    return X.reshape(-1, 1) if X.ndim == 1 else X


def as_1d(y):
    """Any array / Series -> float vector of shape (m,)."""
    return np.asarray(y, dtype=float).ravel()


class BaseModel:
    def fit(self, X, y):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError

    def score(self, X, y):
        raise NotImplementedError

    def _check_fitted(self):
        if not getattr(self, "is_fitted_", False):
            raise ValueError("Model is not fitted yet. Call fit() first.")
