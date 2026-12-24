"""
SVM -- Deforestation analysis  (ML assignment 9)
================================================

Predict Forest_Loss_Area_km2 with a Support Vector Machine regressor (SVR).
Compares a linear kernel with an RBF kernel, then does a small grid search over
C and gamma. Reports MAE, RMSE and R2.

Run:  python machine-learning/svm_deforestation.py
"""

from __future__ import annotations

import math
import os
import sys

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _data import deforestation  # noqa: E402


def _xy(seed: int):
    df = deforestation(seed=seed).drop(columns=["Country"])
    return df.drop(columns=["Forest_Loss_Area_km2"]), df["Forest_Loss_Area_km2"]


def evaluate(kernel: str = "rbf", seed: int = 42) -> dict[str, float]:
    X, y = _xy(seed)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed)
    # SVMs need scaled features; a pipeline scales then fits so the test set is
    # transformed with the training statistics only (no leakage).
    model = make_pipeline(StandardScaler(), SVR(kernel=kernel, C=100, gamma="scale"))
    model.fit(X_tr, y_tr)
    preds = model.predict(X_te)
    return {
        "r2": r2_score(y_te, preds),
        "rmse": math.sqrt(mean_squared_error(y_te, preds)),
        "mae": mean_absolute_error(y_te, preds),
    }


def tuned(seed: int = 42):
    X, y = _xy(seed)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed)
    pipe = make_pipeline(StandardScaler(), SVR())
    grid = {
        "svr__kernel": ["linear", "rbf"],
        "svr__C": [10, 100, 1000],
        "svr__gamma": ["scale", "auto"],
    }
    search = GridSearchCV(pipe, grid, cv=5, scoring="r2")
    search.fit(X_tr, y_tr)
    preds = search.predict(X_te)
    return search.best_params_, r2_score(y_te, preds)


def main() -> None:
    print("SVR linear kernel:", {k: round(v, 3) for k, v in evaluate("linear").items()})
    print("SVR rbf kernel   :", {k: round(v, 3) for k, v in evaluate("rbf").items()})
    best_params, best_r2 = tuned()
    print("Grid search best :", best_params)
    print(f"Tuned test R^2   : {best_r2:.3f}")
    print("Analysis: the strongest drivers of forest loss in this data are "
          "agriculture land %, illegal lumbering and (inversely) policy "
          "strictness -- stricter policy predicts less loss.")


if __name__ == "__main__":
    main()
