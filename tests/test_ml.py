"""Smoke tests for the ML course: each pipeline runs and clears a sane bar."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import regression          # noqa: E402
import classifiers         # noqa: E402
import clustering          # noqa: E402
import neural_net          # noqa: E402
import svm_deforestation   # noqa: E402
import apriori_rules       # noqa: E402


def test_food_linear_regression_fits():
    assert regression.food_linear()["r2"] > 0.6


def test_food_logistic_beats_chance():
    assert regression.food_logistic()["accuracy"] > 0.6


def test_pollution_linear_regression_fits():
    assert regression.pollution_linear()["r2"] > 0.6


def test_pollution_logistic_beats_chance():
    assert regression.pollution_logistic()["accuracy"] > 0.4   # 3 classes


def test_classifier_comparison_runs():
    res = classifiers.compare(*classifiers._prep_food(42))
    assert len(res) == 3
    assert all(m["accuracy"] > 0.5 for m in res.values())


def test_clustering_silhouette_positive():
    import numpy as np
    from _data import food_delivery
    X = clustering._numeric_scaled(food_delivery())
    sils = clustering.compare_clustering(X, k=3)
    assert sils["kmeans_silhouette"] > 0
    assert len(clustering.elbow_inertias(X)) == 8


def test_mlp_classifier_beats_chance():
    assert neural_net.food_mlp_classifier()["accuracy"] > 0.6


def test_mlp_regressor_fits():
    assert neural_net.pollution_mlp_regressor()["r2"] > 0.5


def test_svm_rbf_fits():
    assert svm_deforestation.evaluate("rbf")["r2"] > 0.3


def test_apriori_finds_rules():
    tx = apriori_rules.make_transactions()
    freq = apriori_rules.apriori(tx, min_support=0.3)
    assert len(freq) > 0
    found = apriori_rules.rules(freq, tx)
    assert len(found) > 0
