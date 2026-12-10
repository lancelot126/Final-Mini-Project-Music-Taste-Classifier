"""One place that defines how every model is trained, so all experiments use identical settings."""
import numpy as np
from src.data import Standardizer, random_split, group_split
from src.softmax_regression import SoftmaxRegression
from src.decision_tree import DecisionTree, RandomForest, AdaBoost

ALL_MODELS = ["majority", "softmax", "tree", "forest", "adaboost"]
NICE = {"majority": "majority", "softmax": "softmax (ours)", "tree": "tree (depth 8)",
        "forest": "random forest (50)", "adaboost": "AdaBoost (depth 5, 150)"}


def make_split(df, y, split, seed):
    if split == "random":
        return random_split(y, seed=seed)
    return group_split(df["primary_artist"].values, seed=seed)


def fit_predict(name, X, y, tr, te, k, seed):
    """Train `name` on rows tr (labels y, k classes) and return predicted labels for rows te."""
    if name == "majority":
        return np.full(len(te), np.bincount(y[tr], minlength=k).argmax())
    if name == "softmax":
        sc = Standardizer().fit(X[tr])
        m = SoftmaxRegression(lr=0.1, epochs=100, batch_size=256, l2=1e-3, seed=seed)
        m.fit(sc.transform(X[tr]), y[tr], n_classes=k)
        return m.predict(sc.transform(X[te]))
    if name == "tree":
        return DecisionTree(max_depth=8, seed=seed).fit(X[tr], y[tr], n_classes=k).predict(X[te])
    if name == "forest":
        return RandomForest(n_trees=50, seed=seed).fit(X[tr], y[tr], n_classes=k).predict(X[te])
    if name == "adaboost":
        return AdaBoost(n_estimators=150, max_depth=5, seed=seed).fit(X[tr], y[tr], n_classes=k).predict(X[te])
    raise ValueError(name)
