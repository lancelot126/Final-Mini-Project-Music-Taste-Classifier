"""Sanity checks for our decision tree against scikit-learn. Run: python -m tests.test_tree"""
import numpy as np
from src.decision_tree import DecisionTree, BaggedTrees, RandomForest

rng = np.random.default_rng(0)
n, d, k = 1500, 6, 4
centers = rng.normal(size=(k, d)) * 1.2
y = rng.integers(0, k, n)
X = centers[y] + rng.normal(size=(n, d))
tr, te = np.arange(1000), np.arange(1000, n)

full = DecisionTree().fit(X[tr], y[tr], n_classes=k)
assert (full.predict(X[tr]) == y[tr]).all(), "unlimited-depth tree should memorize continuous training data"
print("unlimited tree memorizes training set: OK")

stump = DecisionTree(max_depth=1).fit(X[tr], y[tr], n_classes=k)
assert stump.n_leaves_ == 2 and stump.depth_ == 1
print("depth-1 tree has 2 leaves: OK")

try:
    from sklearn.tree import DecisionTreeClassifier
    for depth in (3, 6):
        ours = DecisionTree(max_depth=depth).fit(X[tr], y[tr], n_classes=k)
        ref = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(X[tr], y[tr])
        a, b = (ours.predict(X[te]) == y[te]).mean(), ref.score(X[te], y[te])
        print(f"depth {depth}: ours {a:.3f} vs sklearn {b:.3f}")
        assert abs(a - b) < 0.04
    print("matches sklearn within 4 points: OK")
except ImportError:
    print("sklearn not installed, skipped comparison")

rf = RandomForest(n_trees=20, seed=0).fit(X[tr], y[tr], n_classes=k)
print(f"random forest test accuracy: {(rf.predict(X[te]) == y[te]).mean():.3f}  (single tree: {(full.predict(X[te]) == y[te]).mean():.3f})")

bag = BaggedTrees(n_trees=20, seed=0).fit(X[tr], y[tr], n_classes=k)
bag_acc = (bag.predict(X[te]) == y[te]).mean()
print(f"bagged trees test accuracy: {bag_acc:.3f}   out-of-bag estimate: {bag.oob_score_:.3f}")
assert bag_acc > (full.predict(X[te]) == y[te]).mean(), "bagging should beat one unlimited tree here"
assert abs(bag.oob_score_ - bag_acc) < 0.06, "OOB score should be close to test accuracy"
last = None
for last in bag.staged_predict_proba(X[te]):
    pass
assert np.allclose(last, bag.predict_proba(X[te]))
print("bagging beats single tree, OOB close to test, staged predictions consistent: OK")

# ---- sample weights: integer weights must behave like replicated rows
w = rng.integers(1, 4, len(tr))
a = DecisionTree(max_depth=4).fit(X[tr], y[tr], n_classes=k, sample_weight=w)
b = DecisionTree(max_depth=4).fit(np.repeat(X[tr], w, axis=0), np.repeat(y[tr], w), n_classes=k)
assert (a.predict(X[te]) == b.predict(X[te])).all()
print("weighted tree == tree on replicated rows: OK")

# ---- AdaBoost
from src.decision_tree import AdaBoost
shallow = DecisionTree(max_depth=3).fit(X[tr], y[tr], n_classes=k)
ada = AdaBoost(n_estimators=50, max_depth=3, seed=0).fit(X[tr], y[tr], n_classes=k)
sa, ss = (ada.predict(X[te]) == y[te]).mean(), (shallow.predict(X[te]) == y[te]).mean()
print(f"AdaBoost(50 x depth-3) test accuracy {sa:.3f} vs. single depth-3 tree {ss:.3f}")
assert sa > ss
*_, last = ada.staged_predict(X[te])
assert (last == ada.predict(X[te])).all()
try:
    import warnings
    from sklearn.ensemble import AdaBoostClassifier
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = AdaBoostClassifier(DecisionTreeClassifier(max_depth=3, random_state=0), n_estimators=50,
                                 random_state=0).fit(X[tr], y[tr])
    print(f"   sklearn AdaBoost reference: {ref.score(X[te], y[te]):.3f}")
    assert abs(sa - ref.score(X[te], y[te])) < 0.08
except ImportError:
    pass
print("AdaBoost sanity checks: OK")
