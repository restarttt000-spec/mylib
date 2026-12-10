"""Evaluation metrics. Each takes (y_true, y_pred) and returns one number."""
import numpy as np


def _prep(y_true, y_pred):
    return np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()


# ---------------- regression (lower is better, except R2) ----------------
def mae(y_true, y_pred):
    """Mean Absolute Error: average size of the mistakes."""
    y_true, y_pred = _prep(y_true, y_pred)
    return np.mean(np.abs(y_true - y_pred))


def mse(y_true, y_pred):
    """Mean Squared Error: like MAE but big mistakes count extra."""
    y_true, y_pred = _prep(y_true, y_pred)
    return np.mean((y_true - y_pred) ** 2)


def rmse(y_true, y_pred):
    """Square root of MSE, in the same units as y."""
    return np.sqrt(mse(y_true, y_pred))


def r2_score(y_true, y_pred):
    """1 = perfect, 0 = no better than always predicting the mean."""
    y_true, y_pred = _prep(y_true, y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0:
        return 0.0
    return 1 - ss_res / ss_tot


# ---------------- classification (higher is better) ----------------
def accuracy(y_true, y_pred):
    """Fraction of correct predictions."""
    y_true, y_pred = _prep(y_true, y_pred)
    return np.mean(y_true == y_pred)


def confusion_matrix(y_true, y_pred):
    """Rows = true class, columns = predicted class (classes sorted)."""
    y_true, y_pred = _prep(y_true, y_pred)
    classes = np.unique(np.concatenate([y_true, y_pred]))
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    for i, c_true in enumerate(classes):
        for j, c_pred in enumerate(classes):
            cm[i, j] = np.sum((y_true == c_true) & (y_pred == c_pred))
    return cm


def balanced_accuracy(y_true, y_pred):
    """Average of the per-class recall. Fair when classes are imbalanced."""
    y_true, y_pred = _prep(y_true, y_pred)
    recalls = [np.mean(y_pred[y_true == c] == c) for c in np.unique(y_true)]
    return np.mean(recalls)


def precision_recall_f1(y_true, y_pred, positive=1):
    y_true, y_pred = _prep(y_true, y_pred)
    tp = np.sum((y_pred == positive) & (y_true == positive))
    fp = np.sum((y_pred == positive) & (y_true != positive))
    fn = np.sum((y_pred != positive) & (y_true == positive))
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return precision, recall, f1


def f1_score(y_true, y_pred, positive=1, average="binary"):
    """F1 = balance between precision and recall.
    average="binary": F1 of the `positive` class (use for 0/1 problems).
    average="macro" : mean F1 over all classes (use for 3+ classes)."""
    if average == "macro":
        y_true = np.asarray(y_true).ravel()
        return np.mean([precision_recall_f1(y_true, y_pred, c)[2]
                        for c in np.unique(y_true)])
    return precision_recall_f1(y_true, y_pred, positive)[2]
