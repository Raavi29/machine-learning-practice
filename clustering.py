"""
Clustering: K-Means + Hierarchical  (ML assignments 5 & 6, clustering part)
===========================================================================

Groups food-delivery orders and pollution records into clusters, picks the
number of clusters with the Elbow method, and compares K-Means with
Agglomerative (hierarchical) clustering using the silhouette score.

Run:  python machine-learning/clustering.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _data import food_delivery, global_pollution  # noqa: E402


def _numeric_scaled(df: pd.DataFrame) -> np.ndarray:
    numeric = df.select_dtypes(include="number")
    return StandardScaler().fit_transform(numeric)


def elbow_inertias(X: np.ndarray, k_max: int = 8) -> list[float]:
    """Inertia (within-cluster sum of squares) for k = 1..k_max.
    Plot these and look for the 'elbow' where the drop flattens out."""
    return [KMeans(n_clusters=k, n_init=10, random_state=42).fit(X).inertia_
            for k in range(1, k_max + 1)]


def compare_clustering(X: np.ndarray, k: int = 3) -> dict[str, float]:
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X)
    hc = AgglomerativeClustering(n_clusters=k).fit_predict(X)
    return {
        "kmeans_silhouette": silhouette_score(X, km),
        "hierarchical_silhouette": silhouette_score(X, hc),
    }


def main() -> None:
    for name, df in (("Food delivery", food_delivery()),
                     ("Global pollution", global_pollution())):
        X = _numeric_scaled(df)
        print(f"=== {name} ===")
        inertias = elbow_inertias(X)
        print("  elbow inertias (k=1..8):", [round(v) for v in inertias])
        print("  silhouettes:", {k: round(v, 3)
                                  for k, v in compare_clustering(X, k=3).items()})
        print("  (A higher silhouette, closer to 1, means tighter, better-"
              "separated clusters.)")


if __name__ == "__main__":
    main()
