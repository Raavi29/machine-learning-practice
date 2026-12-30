# Machine learning practice

The standard methods, each tried on the same three problems: food delivery time, air pollution and deforestation.

| File | Methods |
|---|---|
| `regression.py` | Linear and logistic regression |
| `classifiers.py` | Naive Bayes, KNN and a decision tree, with cross-validation to choose K |
| `clustering.py` | K-Means and hierarchical clustering, elbow and silhouette |
| `neural_net.py` | A feed-forward network |
| `svm_deforestation.py` | Support vector regression with a grid search |
| `apriori_rules.py` | Association rules written from scratch: support, confidence and lift |

**The data is synthetic.** The course's own files are not mine to share, so `_data.py` makes tables with the same columns and a fixed seed. The scores show that the code works, not how these methods do on real data.

## Run it

```
pip install -r requirements.txt
python classifiers.py
pytest tests        # 10 tests
```

The [study notes](docs/GUIDE.md) list the score of each method and what it means.

## About this repo

This is a worked project based on a Tutedude course, and I am still studying it. It is coursework, not original research, and nothing here was submitted to the course.
