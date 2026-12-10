"""Basic correctness checks. Run with:  pytest -q   (or  python test_library.py)"""
import numpy as np
from metrics import *
from preprocessing import StandardScaler, train_test_split, polynomial_features
from linear_regression import LinearRegression, PolynomialRegression
from logistic_regression import LogisticRegression, sigmoid
from evaluate import evaluate, evaluate_classification, compare_hyperparameter


def test_linear_recovers_line():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2000, 1))
    y = 3 * x[:, 0] + 2 + rng.normal(0, 0.1, 2000)
    m = LinearRegression(alpha=0.1, num_iters=500).fit(x, y)
    assert abs(m.w[0] - 3) < 0.05 and abs(m.b - 2) < 0.05
    assert m.score(x, y) > 0.99


def test_polynomial_beats_linear_on_curve():
    rng = np.random.default_rng(1)
    x = rng.uniform(-3, 3, size=(1000, 1))
    y = 2 * x[:, 0] ** 2 - 3 * x[:, 0] + 1 + rng.normal(0, 0.2, 1000)
    lin = LinearRegression(num_iters=500).fit(StandardScaler().fit_transform(x), y)
    poly = PolynomialRegression(degree=2).fit(x, y)
    assert poly.score(x, y) > 0.98 > lin.score(StandardScaler().fit_transform(x), y)


def test_logistic_initial_cost_and_accuracy():
    X = np.array([[1.], [2.], [3.], [4.]]); y = np.array([0, 0, 1, 1])
    from logistic_regression import compute_cost
    assert abs(compute_cost(X, y, np.zeros(1), 0.0) - np.log(2)) < 1e-9   # w=0 -> ln 2
    m = LogisticRegression(alpha=0.1, num_iters=5000).fit(X, y)
    assert m.J_history[-1] < m.J_history[0]                              # cost goes down
    assert list(m.predict(X)) == [0, 0, 1, 1]


def test_regularization_shrinks_weights():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(200, 5)); y = X @ np.arange(1, 6) + rng.normal(size=200)
    w0 = np.linalg.norm(LinearRegression(num_iters=800).fit(X, y).w)
    w1 = np.linalg.norm(LinearRegression(num_iters=800, lam=500).fit(X, y).w)
    assert w1 < w0


def test_metrics_hand_computed():
    yt = np.array([1, 1, 1, 0, 0, 0, 0, 0]); yp = np.array([1, 1, 0, 0, 0, 0, 0, 1])
    assert accuracy(yt, yp) == 6 / 8
    assert abs(balanced_accuracy(yt, yp) - (2 / 3 + 4 / 5) / 2) < 1e-12
    assert abs(f1_score(yt, yp) - 2 * 2 / (2 * 2 + 1 + 1)) < 1e-12   # tp=2, fp=1, fn=1
    a = np.array([1., 2., 3.]); b = np.array([2., 2., 5.])
    assert abs(mae(a, b) - 1.0) < 1e-12 and abs(mse(a, b) - 5 / 3) < 1e-12
    assert r2_score(a, a) == 1.0


def test_scaler_and_split():
    X = np.random.default_rng(3).normal(5, 2, size=(500, 3))
    Z = StandardScaler().fit_transform(X)
    assert np.allclose(Z.mean(0), 0, atol=1e-9) and np.allclose(Z.std(0), 1)
    a, b, c, d = train_test_split(X, np.arange(500), test_size=0.2)
    assert len(b) == 100 and len(a) == 400 and set(c).isdisjoint(set(d))


def test_evaluate_and_compare():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(500, 2)); y = (X[:, 0] + X[:, 1] > 0).astype(float)
    m = LogisticRegression(num_iters=500).fit(X, y)
    res = evaluate(m, X, y, X, y, "classification", verbose=False)
    assert set(res["test"]) == {"accuracy", "balanced_accuracy", "f1"}
    table = compare_hyperparameter(LogisticRegression, "alpha", [0.01, 0.1], X, y, X, y,
                                   "classification", num_iters=300)
    assert len(table) == 2


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("passed:", name)
