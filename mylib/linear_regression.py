"""Linear and Polynomial Regression (gradient descent, optional L2 regularization)."""
import numpy as np
from base import BaseModel, as_2d, as_1d
from optimizers import gradient_descent
from metrics import r2_score
from preprocessing import polynomial_features, StandardScaler


def compute_cost(X, y, w, b, lam=0.0):
    """Squared error / 2m, plus the L2 penalty lam/(2m) * sum(w^2)."""
    m = X.shape[0]
    error = (X @ w + b) - y
    return np.sum(error ** 2) / (2 * m) + lam * np.sum(w ** 2) / (2 * m)


def compute_gradient(X, y, w, b, lam=0.0):
    """Direction of steepest increase of the cost. The bias is not penalised."""
    m = X.shape[0]
    error = (X @ w + b) - y
    dj_dw = (X.T @ error) / m + lam * w / m
    dj_db = np.sum(error) / m
    return dj_dw, dj_db


class LinearRegression(BaseModel):
    """alpha = learning rate, num_iters = steps, lam = regularization strength."""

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
        lam = self.lam
        grad_fn = lambda X, y, w, b: compute_gradient(X, y, w, b, lam)
        cost_fn = lambda X, y, w, b: compute_cost(X, y, w, b, lam)
        self.w, self.b, self.J_history, self.n_iter_ = gradient_descent(
            X, y, np.zeros(X.shape[1]), 0.0, self.alpha, self.num_iters,
            grad_fn, cost_fn, self.verbose, self.record_every, self.tol)
        self.is_fitted_ = True
        return self

    def predict(self, X):
        self._check_fitted()
        return as_2d(X) @ self.w + self.b

    def score(self, X, y):
        """R^2 score."""
        return r2_score(as_1d(y), self.predict(X))


class PolynomialRegression(BaseModel):
    """Linear regression on [x, x^2, ..., x^degree]. Scaling is done inside,
    because powers of x have wildly different sizes."""

    def __init__(self, degree=2, alpha=0.1, num_iters=3000, lam=0.0,
                 verbose=False, record_every=None, tol=None):
        self.degree = degree
        self.alpha = alpha
        self.num_iters = num_iters
        self.lam = lam
        self.verbose = verbose
        self.record_every = record_every
        self.tol = tol

    def _expand(self, X):
        return self.scaler_.transform(polynomial_features(X, self.degree))

    def fit(self, X, y):
        X_poly = polynomial_features(X, self.degree)
        self.scaler_ = StandardScaler().fit(X_poly)
        self.model_ = LinearRegression(self.alpha, self.num_iters, self.lam,
                                       self.verbose, self.record_every, self.tol)
        self.model_.fit(self.scaler_.transform(X_poly), y)
        self.J_history = self.model_.J_history
        self.n_iter_ = self.model_.n_iter_
        self.is_fitted_ = True
        return self

    def predict(self, X):
        self._check_fitted()
        return self.model_.predict(self._expand(X))

    def score(self, X, y):
        return r2_score(as_1d(y), self.predict(X))
