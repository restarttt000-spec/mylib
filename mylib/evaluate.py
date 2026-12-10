"""Evaluation helpers: report metrics, compare hyperparameters, log experiments."""
import os
import numpy as np
import pandas as pd
from metrics import (mae, mse, rmse, r2_score, accuracy,
                      balanced_accuracy, f1_score)

LOWER_IS_BETTER = {"mae", "mse", "rmse"}


def evaluate_regression(y_true, y_pred):
    return {"mae": mae(y_true, y_pred), "mse": mse(y_true, y_pred),
            "rmse": rmse(y_true, y_pred), "r2": r2_score(y_true, y_pred)}


def evaluate_classification(y_true, y_pred):
    n_classes = len(np.unique(y_true))
    return {"accuracy": accuracy(y_true, y_pred),
            "balanced_accuracy": balanced_accuracy(y_true, y_pred),
            "f1": f1_score(y_true, y_pred, average="binary" if n_classes <= 2 else "macro")}


def _metrics(task, y_true, y_pred):
    return evaluate_regression(y_true, y_pred) if task == "regression" \
        else evaluate_classification(y_true, y_pred)


def evaluate(model, X_train, y_train, X_test, y_test, task="regression",
             main=None, verbose=True):
    """Metrics on train AND test side by side. A big gap = overfitting."""
    main = main or ("r2" if task == "regression" else "accuracy")
    train = _metrics(task, y_train, model.predict(X_train))
    test = _metrics(task, y_test, model.predict(X_test))
    if verbose:
        print(f"{'metric':<20}{'train':>12}{'test':>12}")
        for k in train:
            print(f"{k:<20}{train[k]:>12.4f}{test[k]:>12.4f}")
        if task == "regression":
            bad = test["mse"] > 1.5 * train["mse"]          # test error much larger
        else:
            bad = train[main] - test[main] > 0.05 if main not in LOWER_IS_BETTER else False
        print("WARNING: test is much worse than train -> overfitting "
              "(try more regularization or a simpler model)" if bad
              else "Train and test are close -> no sign of overfitting.")
    return {"train": train, "test": test}


def compare_hyperparameter(model_class, param, values, X_train, y_train,
                           X_val, y_val, task="regression", metric=None, **fixed):
    """Train one model per value of `param` and print a table.
    Example: compare_hyperparameter(LinearRegression, "alpha", [0.01, 0.1, 1], ...)"""
    metric = metric or ("r2" if task == "regression" else "accuracy")
    rows = []
    for v in values:
        try:
            with np.errstate(all="ignore"):
                model = model_class(**{param: v}, **fixed).fit(X_train, y_train)
                tr = _metrics(task, y_train, model.predict(X_train))[metric]
                va = _metrics(task, y_val, model.predict(X_val))[metric]
        except ValueError:                     # e.g. learning rate too high
            tr = va = float("nan")
        rows.append({param: v, f"train_{metric}": tr, f"val_{metric}": va})
    table = pd.DataFrame(rows)
    valid = table[f"val_{metric}"].dropna()
    if len(valid):
        best = valid.idxmin() if metric in LOWER_IS_BETTER else valid.idxmax()
        table["best"] = ["<--" if i == best else "" for i in table.index]
    print(table.to_string(index=False))
    return table


class ExperimentLog:
    """Appends one row per experiment to a CSV: what changed, the score, notes.
    This is the record of tried and discarded ideas for the Kaggle report."""

    def __init__(self, path="experiments.csv"):
        self.path = path

    def add(self, name, params, val_score, note=""):
        row = pd.DataFrame([{"name": name, "params": str(params),
                             "val_score": round(float(val_score), 5), "note": note}])
        row.to_csv(self.path, mode="a", header=not os.path.exists(self.path), index=False)

    def show(self):
        return pd.read_csv(self.path)
