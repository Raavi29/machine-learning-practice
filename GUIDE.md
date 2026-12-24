# Machine Learning — study guide

Nine assignments built around three datasets the course provides on Google
Drive: **Food Delivery Time**, **Global Pollution Analysis**, and
**Deforestation**. The assignments walk up the ladder of techniques: regression
→ classifiers → clustering → neural nets → CNN/evaluation → association rules →
SVM.

## Important: the data
The course's CSVs belong to Tutedude, so this repo does **not** include them.
Each script runs on **synthetic data with the same columns** (see `_data.py`),
using a fixed seed, so everything runs and all tests pass offline. To use the
real data, download the CSV from the course and `pandas.read_csv` it in place of
the generator — the columns line up.

## Setup / run / test
```
pip install -r machine-learning/requirements.txt
python machine-learning/regression.py
python machine-learning/classifiers.py
python machine-learning/clustering.py
python machine-learning/neural_net.py
python machine-learning/svm_deforestation.py
python machine-learning/apriori_rules.py
pytest machine-learning/tests          # 10 tests, all pass
```

## How the 9 assignments map to the files

| # | Assignment | File(s) | Technique | Result (synthetic) |
|---|-----------|---------|-----------|--------------------|
| 1 | Food Delivery — regression | `regression.py` | Linear + Logistic | R² ≈ 0.92 / acc ≈ 0.85 |
| 2 | Pollution — regression | `regression.py` | Linear + Logistic | R² ≈ 0.95 / acc ≈ 0.65 |
| 3 | Food Delivery — classifiers | `classifiers.py` | NB vs KNN vs Tree (+ CV for K) | acc ≈ 0.68–0.75 |
| 4 | Pollution — classifiers | `classifiers.py` | NB vs KNN vs Tree | acc ≈ 0.63–0.70 |
| 5 | Food Delivery — clustering + NN | `clustering.py`, `neural_net.py` | K-Means, Hierarchical, MLP | silhouette + acc ≈ 0.73 |
| 6 | Pollution — clustering + NN | `clustering.py`, `neural_net.py` | K-Means, Hierarchical, MLP | silhouette + R² ≈ 0.79 |
| 7 | Food Delivery — CNN + evaluation | `neural_net.py` + guide below | MLP (stand-in) + cross-validation | acc ≈ 0.73 |
| 8 | Pollution — Apriori + evaluation | `apriori_rules.py` | Association rules (support/confidence/lift) | rules with lift > 1 |
| 9 | Deforestation — SVM | `svm_deforestation.py` | SVR linear/RBF + GridSearchCV | R² ≈ 0.87 |

## A few ideas worth really understanding

**Which model, and why.** Assignments 3–4 compare three classifiers on the same
data. There is no "best" model in general — Naive Bayes is fast and surprisingly
good; KNN needs scaling and a tuned K; a Decision Tree is the easiest to explain.
Run `classifiers.py` and compare the accuracy/F1 columns.

**The Elbow and silhouette (clustering).** Clustering has no labels, so you
judge it differently: the Elbow method plots inertia vs. number of clusters and
you pick where the curve bends; the silhouette score (−1 to 1) says how tight and
separated the clusters are. See `clustering.py`.

**Support, confidence, lift (Apriori).** A rule "A ⇒ B" has support (how often A
and B occur together), confidence (how often B follows A), and lift (confidence
÷ how common B is). **Lift > 1** is the signal that the association is real, not
just B being common. `apriori_rules.py` computes all three from scratch.

## On assignment 7 (CNN) — honest note
A Convolutional Neural Network is built for images. The brief's suggestion to
"turn delivery locations into images" is unusual for tabular data, and a real
CNN needs TensorFlow/Keras (heavy, and not installed here). So this course uses
scikit-learn's **MLP** (a genuine feed-forward neural network) for the neural
part, in `neural_net.py`, plus cross-validation (`classifiers.py`,
`svm_deforestation.py`) for the "evaluation/validation" requirement. If you want
a true CNN later, install TensorFlow and add a small Keras model:

```python
# sketch only — needs: pip install tensorflow
from tensorflow import keras
model = keras.Sequential([
    keras.layers.Conv2D(16, 3, activation="relu", input_shape=(H, W, C)),
    keras.layers.MaxPooling2D(),
    keras.layers.Flatten(),
    keras.layers.Dense(32, activation="relu"),
    keras.layers.Dense(1, activation="sigmoid"),
])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
```

## On submission
Tutedude wants `.ipynb` / Colab links. These are `.py` scripts so they can be
tested; paste each into notebook cells with markdown explanations in your own
words. I did **not** submit anything or create Colab links in your name.
