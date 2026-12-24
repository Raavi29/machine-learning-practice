"""
Neural networks  (ML assignments 5 & 6, NN part; stand-in for assignment 7 CNN)
===============================================================================

Uses scikit-learn's MLP (Multi-Layer Perceptron) -- a real feed-forward neural
network -- so it runs without TensorFlow/Keras (which are heavy and not needed
to learn the idea).

- MLPClassifier: Food delivery Fast vs Delayed.
- MLPRegressor:  Pollution Energy_Recovered.

On assignment 7 (CNN): a convolutional network needs image inputs and
TensorFlow/Keras. The brief's idea of "turn locations into images" is unusual
for tabular data. The honest approach, explained in GUIDE.md, is to use this MLP
as the neural network for tabular features; if you want a true CNN later, the
guide shows the Keras architecture to add once TensorFlow is installed.

Run:  python machine-learning/neural_net.py
"""

from __future__ import annotations

import math
import os
import sys

import pandas as pd
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _data import food_delivery, global_pollution  # noqa: E402


def food_mlp_classifier(seed: int = 42):
    df = food_delivery(seed=seed).drop(columns=["Order_ID", "Delivery_Time"])
    df = pd.get_dummies(df, columns=["Weather_Conditions", "Traffic_Conditions",
                                     "Order_Priority", "Order_Time", "Vehicle_Type"],
                        drop_first=True)
    X, y = df.drop(columns=["Delayed"]), df["Delayed"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y)
    scaler = StandardScaler().fit(X_tr)
    model = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=2000,
                          random_state=seed)
    model.fit(scaler.transform(X_tr), y_tr)
    preds = model.predict(scaler.transform(X_te))
    return {"accuracy": accuracy_score(y_te, preds)}


def pollution_mlp_regressor(seed: int = 42):
    df = global_pollution(seed=seed).drop(columns=["Country", "Severity"])
    X, y = df.drop(columns=["Energy_Recovered_GWh"]), df["Energy_Recovered_GWh"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed)
    scaler = StandardScaler().fit(X_tr)
    model = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=3000,
                         random_state=seed)
    model.fit(scaler.transform(X_tr), y_tr)
    preds = model.predict(scaler.transform(X_te))
    return {"r2": r2_score(y_te, preds),
            "rmse": math.sqrt(mean_squared_error(y_te, preds))}


def main() -> None:
    print("Food delivery -- MLP classifier (Fast vs Delayed):")
    print("  ", food_mlp_classifier())
    print("Pollution -- MLP regressor (Energy_Recovered):")
    print("  ", pollution_mlp_regressor())


if __name__ == "__main__":
    main()
