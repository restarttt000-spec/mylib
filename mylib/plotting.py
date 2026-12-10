"""Plots for the reports: loss curve, regression curve, decision boundary, hyperparameters."""
import numpy as np
import matplotlib.pyplot as plt


def plot_loss_curve(model, title="Loss curve"):
    """Cost vs iteration. It should fall smoothly; if it rises, lower alpha."""
    n = len(model.J_history)
    steps = np.linspace(0, model.n_iter_, n)
    plt.figure(figsize=(6, 4))
    plt.plot(steps, model.J_history)
    plt.xlabel("iteration"); plt.ylabel("cost"); plt.title(title)
    plt.grid(alpha=0.3); plt.show()


def plot_regression_curve(model, X, y, title="Regression fit"):
    """Data points and the fitted line/curve (single feature only)."""
    X = np.asarray(X, dtype=float).reshape(-1, 1)
    grid = np.linspace(X.min(), X.max(), 300).reshape(-1, 1)
    plt.figure(figsize=(6, 4))
    plt.scatter(X, y, s=8, alpha=0.4, label="data")
    plt.plot(grid, model.predict(grid), color="red", label="model")
    plt.xlabel("x"); plt.ylabel("y"); plt.title(title); plt.legend(); plt.show()


def plot_decision_boundary(model, X, y, title="Decision boundary"):
    """Colours the plane by predicted class (two features only)."""
    X = np.asarray(X, dtype=float)
    x0 = np.linspace(X[:, 0].min() - 1, X[:, 0].max() + 1, 200)
    x1 = np.linspace(X[:, 1].min() - 1, X[:, 1].max() + 1, 200)
    g0, g1 = np.meshgrid(x0, x1)
    pred = model.predict(np.c_[g0.ravel(), g1.ravel()]).reshape(g0.shape)
    plt.figure(figsize=(6, 5))
    plt.contourf(g0, g1, pred, alpha=0.25)
    plt.scatter(X[:, 0], X[:, 1], c=y, s=8)
    plt.xlabel("feature 1"); plt.ylabel("feature 2"); plt.title(title); plt.show()


def plot_hyperparameter(table, param, metric="val_r2", log_x=False):
    """Plot the table returned by compare_hyperparameter."""
    plt.figure(figsize=(6, 4))
    for col in table.columns:
        if col.startswith("train_") or col.startswith("val_"):
            plt.plot(table[param], table[col], marker="o", label=col)
    if log_x:
        plt.xscale("log")
    plt.xlabel(param); plt.ylabel("score"); plt.legend(); plt.grid(alpha=0.3); plt.show()
