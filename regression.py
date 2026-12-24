"""
Regression & logistic regression  (ML assignments 1 & 2)
========================================================

Assignment 1 (Food Delivery): predict Delivery_Time with Linear Regression, and
classify Fast/Delayed with Logistic Regression.
Assignment 2 (Global Pollution): predict Energy_Recovered with Linear
Regression, and classify pollution Severity with Logistic Regression.

Runs on synthetic data matching the course schema (see _data.py).

Run:  python machine-learning/regression.py
"""

from __future__ import annotations

import math
import os
import sys

import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, mean_absolute_error,
                             mean_squared_error, r2_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _data import food_delivery, global_pollution  # noqa: E402


def _encode(df: pd.DataFrame, categorical: list[str]) -> pd.DataFrame:
    return pd.get_dummies(df, columns=categorical, drop_first=True)


# --------------------------- Food delivery -------------------------------- #
def food_linear(seed: int = 42):
    df = food_delivery(seed=seed).drop(columns=["Order_ID", "Delayed"])
    df = _encode(df, ["Weather_Conditions", "Traffic_Conditions",
                      "Order_Priority", "Order_Time", "Vehicle_Type"])
    X = df.drop(columns=["Delivery_Time"])
    y = df["Delivery_Time"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed)
    model = LinearRegression().fit(X_tr, y_tr)
    preds = model.predict(X_te)
    return {
        "r2": r2_score(y_te, preds),
        "rmse": math.sqrt(mean_squared_error(y_te, preds)),
        "mae": mean_absolute_error(y_te, preds),
    }


def food_logistic(seed: int = 42):
    df = food_delivery(seed=seed).drop(columns=["Order_ID", "Delivery_Time"])
    df = _encode(df, ["Weather_Conditions", "Traffic_Conditions",
                      "Order_Priority", "Order_Time", "Vehicle_Type"])
    X = df.drop(columns=["Delayed"])
    y = df["Delayed"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y)
    scaler = StandardScaler().fit(X_tr)
    model = LogisticRegression(max_iter=1000).fit(scaler.transform(X_tr), y_tr)
    preds = model.predict(scaler.transform(X_te))
    return {"accuracy": accuracy_score(y_te, preds)}


# --------------------------- Global pollution ----------------------------- #
def pollution_linear(seed: int = 42):
    df = global_pollution(seed=seed).drop(columns=["Country", "Severity"])
    X = df.drop(columns=["Energy_Recovered_GWh"])
    y = df["Energy_Recovered_GWh"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed)
    model = LinearRegression().fit(X_tr, y_tr)
    preds = model.predict(X_te)
    return {
        "r2": r2_score(y_te, preds),
        "rmse": math.sqrt(mean_squared_error(y_te, preds)),
        "mae": mean_absolute_error(y_te, preds),
    }


def pollution_logistic(seed: int = 42):
    df = global_pollution(seed=seed).drop(columns=["Country"])
    # The air-pollution index defines Severity, so drop it to avoid giving the
    # answer away; classify from the other pollution/energy features.
    df = df.drop(columns=["Air_Pollution_Index"])
    X = df.drop(columns=["Severity"])
    y = df["Severity"].astype(str)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y)
    scaler = StandardScaler().fit(X_tr)
    model = LogisticRegression(max_iter=1000).fit(scaler.transform(X_tr), y_tr)
    preds = model.predict(scaler.transform(X_te))
    return {"accuracy": accuracy_score(y_te, preds)}


def main() -> None:
    print("Food delivery -- Linear Regression (predict Delivery_Time):")
    print("  ", food_linear())
    print("Food delivery -- Logistic Regression (Fast vs Delayed):")
    print("  ", food_logistic())
    print("Pollution -- Linear Regression (predict Energy_Recovered):")
    print("  ", pollution_linear())
    print("Pollution -- Logistic Regression (Severity Low/Medium/High):")
    print("  ", pollution_logistic())


if __name__ == "__main__":
    main()
