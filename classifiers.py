"""
Classifier comparison: Naive Bayes vs KNN vs Decision Tree
(ML assignments 3 & 4)
==========================================================

Assignment 3 (Food Delivery): classify Fast vs Delayed.
Assignment 4 (Global Pollution): classify Severity (Low/Medium/High).
Each trains all three models and reports accuracy + F1 so you can compare.

Run:  python machine-learning/classifiers.py
"""

from __future__ import annotations

import os
import sys

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _data import food_delivery, global_pollution  # noqa: E402


def _prep_food(seed: int):
    df = food_delivery(seed=seed).drop(columns=["Order_ID", "Delivery_Time"])
    df = pd.get_dummies(df, columns=["Weather_Conditions", "Traffic_Conditions",
                                     "Order_Priority", "Order_Time", "Vehicle_Type"],
                        drop_first=True)
    return df.drop(columns=["Delayed"]), df["Delayed"]


def _prep_pollution(seed: int):
    df = global_pollution(seed=seed).drop(columns=["Country", "Air_Pollution_Index"])
    return df.drop(columns=["Severity"]), df["Severity"].astype(str)


def best_k(X_tr, y_tr, seed: int) -> int:
    """Pick K for KNN by 5-fold cross-validation (hyperparameter tuning)."""
    best, best_score = 3, -1.0
    for k in range(3, 16, 2):
        score = cross_val_score(KNeighborsClassifier(n_neighbors=k),
                                X_tr, y_tr, cv=5).mean()
        if score > best_score:
            best, best_score = k, score
    return best


def compare(X, y, seed: int = 42) -> dict[str, dict[str, float]]:
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y)
    scaler = StandardScaler().fit(X_tr)
    X_tr_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_te)

    k = best_k(X_tr_s, y_tr, seed)
    models = {
        "NaiveBayes": (GaussianNB(), X_tr_s, X_te_s),
        f"KNN(k={k})": (KNeighborsClassifier(n_neighbors=k), X_tr_s, X_te_s),
        "DecisionTree": (DecisionTreeClassifier(max_depth=5, min_samples_split=5,
                                                random_state=seed), X_tr, X_te),
    }
    results = {}
    for name, (model, Xtr, Xte) in models.items():
        model.fit(Xtr, y_tr)
        preds = model.predict(Xte)
        results[name] = {
            "accuracy": accuracy_score(y_te, preds),
            "f1_macro": f1_score(y_te, preds, average="macro"),
        }
    return results


def main() -> None:
    print("=== Food delivery: Fast vs Delayed ===")
    for name, m in compare(*_prep_food(42)).items():
        print(f"  {name:16s} acc={m['accuracy']:.3f}  f1={m['f1_macro']:.3f}")
    print("\n=== Pollution: Severity Low/Medium/High ===")
    for name, m in compare(*_prep_pollution(42)).items():
        print(f"  {name:16s} acc={m['accuracy']:.3f}  f1={m['f1_macro']:.3f}")


if __name__ == "__main__":
    main()
