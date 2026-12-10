# Kaggle workflow, following the proposal:
#   explore data -> baseline EARLY -> local validation -> change ONE thing at a time
#   -> log every experiment (also the failed ones) -> final submission.
# Paste each "# %%" block into its own notebook cell.

# %% CELL 1: setup  (upload the library .py files as a Kaggle Dataset first)
import sys
sys.path.append("/kaggle/input/YOUR-DATASET-NAME")
import numpy as np
import pandas as pd
from preprocessing import prepare_tabular, StandardScaler, train_test_split
from linear_regression import LinearRegression, PolynomialRegression
from logistic_regression import LogisticRegression
from evaluate import evaluate, compare_hyperparameter, ExperimentLog
from plotting import plot_loss_curve

# %% CELL 2: settings  (the ONLY cell you edit)
TASK = "classification"            # "classification" (0/1 labels) or "regression"
METRIC = "accuracy"                # what the competition scores: accuracy, f1, r2, mse, mae...
TRAIN_CSV = "/kaggle/input/YOUR-COMPETITION/train.csv"
TEST_CSV = "/kaggle/input/YOUR-COMPETITION/test.csv"
TARGET = "target"                  # column to predict
ID_COL = "id"                      # id column in test.csv (used for the submission)
DROP = []                          # other columns to ignore

# %% CELL 3: look at the data (always do this first)
train = pd.read_csv(TRAIN_CSV)
test = pd.read_csv(TEST_CSV)
print(train.shape, test.shape)
print(train.head())
print(train.isna().sum()[train.isna().sum() > 0])

# %% CELL 4: make everything numeric (fills gaps, one-hot encodes text)
X, y, X_test, names = prepare_tabular(train, test, TARGET, drop_cols=[ID_COL] + DROP)
# classification with text labels? map them to 0/1 here, e.g.:
# y = (y == "Yes").astype(int)
y = y.astype(float)
print(X.shape, "features:", len(names))

# %% CELL 5: local validation split + scaling (fit the scaler on train only)
X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, seed=0)
scaler = StandardScaler().fit(X_tr)
X_tr_s, X_val_s = scaler.transform(X_tr), scaler.transform(X_val)

# %% CELL 6: baseline (submit something EARLY, improve later)
Model = LogisticRegression if TASK == "classification" else LinearRegression
model = Model(alpha=0.1, num_iters=1000).fit(X_tr_s, y_tr)
result = evaluate(model, X_tr_s, y_tr, X_val_s, y_val, TASK, main=METRIC)
log = ExperimentLog("experiments.csv")
log.add("baseline", {"alpha": 0.1, "num_iters": 1000}, result["test"][METRIC], "first baseline")

# %% CELL 7: change ONE thing at a time, log each result
compare_hyperparameter(Model, "alpha", [0.001, 0.01, 0.1, 0.5], X_tr_s, y_tr,
                       X_val_s, y_val, TASK, metric=METRIC, num_iters=1000)
compare_hyperparameter(Model, "lam", [0, 0.1, 1, 10], X_tr_s, y_tr,
                       X_val_s, y_val, TASK, metric=METRIC, alpha=0.1, num_iters=1000)
# log.add("alpha=0.5", {"alpha": 0.5}, <val score>, "diverged / better / worse because ...")

# %% CELL 8: final model on ALL training data -> submission.csv
BEST = dict(alpha=0.1, num_iters=1000, lam=0.0)        # <- put your best settings here
scaler = StandardScaler().fit(X)
final = Model(**BEST).fit(scaler.transform(X), y)
pred = final.predict(scaler.transform(X_test))
submission = pd.DataFrame({ID_COL: test[ID_COL], TARGET: pred})
submission.to_csv("submission.csv", index=False)       # Kaggle shows it under Output
print(submission.head())
