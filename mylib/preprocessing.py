"""Data preparation: scaling, splitting, polynomial features, Kaggle table cleanup."""
import numpy as np
import pandas as pd


class StandardScaler:
    """Gives every feature mean 0 and spread 1. Fit on TRAIN data only."""

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0)
        self.std[self.std == 0] = 1.0          # constant column: avoid divide by 0
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.mean) / self.std

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def train_test_split(X, y, test_size=0.2, seed=0):
    """Shuffle, then hold out `test_size` of the rows. Returns X_tr, X_te, y_tr, y_te."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).ravel()
    idx = np.random.default_rng(seed).permutation(len(X))
    n_test = int(len(X) * test_size)
    test, train = idx[:n_test], idx[n_test:]
    return X[train], X[test], y[train], y[test]


def polynomial_features(X, degree):
    """[x, x^2, ..., x^degree] for every feature (no cross terms)."""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    return np.hstack([X ** d for d in range(1, degree + 1)])


def prepare_tabular(train_df, test_df, target, drop_cols=(), max_categories=20):
    """Turn raw Kaggle train/test tables into numeric arrays.
    - numeric NaN -> median, text NaN -> "missing"
    - text columns -> one-hot columns (columns with more than
      `max_categories` different values are dropped, e.g. names or ids)
    Returns X_train, y, X_test, feature_names."""
    n_train = len(train_df)
    y = train_df[target].to_numpy()
    drop = set(drop_cols) | {target}
    parts = [d.drop(columns=[c for c in drop if c in d.columns]) for d in (train_df, test_df)]
    full = pd.concat(parts, ignore_index=True)       # same columns for train and test

    text_cols = list(full.select_dtypes(exclude="number").columns)
    too_many = [c for c in text_cols if full[c].nunique() > max_categories]
    full = full.drop(columns=too_many)
    text_cols = [c for c in text_cols if c not in too_many]

    num_cols = list(full.select_dtypes(include="number").columns)
    full[num_cols] = full[num_cols].fillna(full[num_cols].median()).fillna(0)
    for c in text_cols:
        full[c] = full[c].astype(str).fillna("missing")
    full = pd.get_dummies(full, columns=text_cols, dtype=float)

    X = full.to_numpy(dtype=float)
    return X[:n_train], y, X[n_train:], list(full.columns)
