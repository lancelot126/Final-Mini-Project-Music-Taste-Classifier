"""Decision tree (CART), bagging, random forest and AdaBoost implemented from scratch with NumPy.

Split search: for each candidate feature, sort the samples once, take cumulative (weighted) class counts,
and score every threshold between two different consecutive values in a single vectorized pass.
Trees accept optional per-sample weights (needed by AdaBoost); with all weights 1 they behave as before.
"""
import numpy as np


def impurity(counts, criterion="gini"):
    """counts: (..., k) (weighted) class counts -> impurity of each row."""
    tot = counts.sum(-1, keepdims=True)
    p = counts / np.maximum(tot, 1e-300)
    if criterion == "gini":
        return 1.0 - (p ** 2).sum(-1)
    return -(p * np.log(p + 1e-12)).sum(-1)          # entropy


class DecisionTree:
    def __init__(self, max_depth=None, min_samples_leaf=1, min_samples_split=2,
                 criterion="gini", max_features=None, seed=0):
        """max_features: None (all), "sqrt", or an int. Used by the random forest."""
        self.max_depth, self.min_samples_leaf, self.min_samples_split = max_depth, min_samples_leaf, min_samples_split
        self.criterion, self.max_features, self.seed = criterion, max_features, seed

    # ---------------------------------------------------------------- training
    def fit(self, X, y, n_classes=None, sample_weight=None):
        self.rng = np.random.default_rng(self.seed)
        n, d = X.shape
        self.k = n_classes or int(y.max()) + 1
        Y = np.eye(self.k)[y]
        if sample_weight is not None:
            Y = Y * np.asarray(sample_weight, dtype=float)[:, None]   # weighted one-hot labels
        self.feature, self.threshold, self.left, self.right, self._counts = [], [], [], [], []
        self.importances_ = np.zeros(d)
        self.depth_ = 0
        self._build(X, Y, np.arange(n), 0)
        self.counts_ = np.array(self._counts)
        total = self.importances_.sum()
        self.importances_ = self.importances_ / total if total > 0 else self.importances_
        self.n_nodes_ = len(self.feature)
        self.n_leaves_ = int(np.sum(np.array(self.feature) == -1))
        del self.rng
        return self

    def _n_feats(self, d):
        if self.max_features is None: return d
        if self.max_features == "sqrt": return max(1, int(np.sqrt(d)))
        return min(d, int(self.max_features))

    def _best_split(self, X, Y, idx):
        n, d = len(idx), X.shape[1]
        Yn = Y[idx]
        total = Yn.sum(0)
        parent = impurity(total, self.criterion)
        feats = np.arange(d) if self._n_feats(d) == d else self.rng.choice(d, self._n_feats(d), replace=False)
        msl = self.min_samples_leaf
        best_gain, best = 1e-12, None
        nl = np.arange(1, n)                                      # number of samples left of each cut
        size_ok = (nl >= msl) & (n - nl >= msl)
        for f in feats:
            xv = X[idx, f]
            order = np.argsort(xv, kind="stable")
            xs = xv[order]
            Ys = Yn[order]
            left = np.cumsum(Ys, axis=0)[:-1]                     # (weighted) class counts left of each cut
            right = np.cumsum(Ys[::-1], axis=0)[::-1][1:]         # counts right of each cut (summed directly, no subtraction)
            valid = (xs[1:] != xs[:-1]) & size_ok
            if not valid.any():
                continue
            wl, wr = left.sum(1), right.sum(1)
            child = np.full(len(valid), np.inf)
            child[valid] = (wl[valid] * impurity(left[valid], self.criterion)
                            + wr[valid] * impurity(right[valid], self.criterion)) / total.sum()
            j = int(np.argmin(child))
            gain = parent - child[j]
            if gain > best_gain:
                thr = (xs[j] + xs[j + 1]) / 2.0
                if thr >= xs[j + 1]:
                    thr = xs[j]
                best_gain, best = gain, (int(f), float(thr), float(gain))
        return best

    def _build(self, X, Y, idx, depth):
        counts = Y[idx].sum(0)
        node = len(self.feature)
        self.feature.append(-1); self.threshold.append(0.0)
        self.left.append(-1); self.right.append(-1); self._counts.append(counts)
        self.depth_ = max(self.depth_, depth)
        n = len(idx)
        if ((self.max_depth is not None and depth >= self.max_depth) or n < self.min_samples_split
                or n < 2 * self.min_samples_leaf or (counts > 0).sum() <= 1):
            return node
        split = self._best_split(X, Y, idx)
        if split is None:
            return node
        f, thr, gain = split
        mask = X[idx, f] <= thr
        self.importances_[f] += counts.sum() * gain
        self.feature[node], self.threshold[node] = f, thr
        self.left[node] = self._build(X, Y, idx[mask], depth + 1)
        self.right[node] = self._build(X, Y, idx[~mask], depth + 1)
        return node

    # -------------------------------------------------------------- prediction
    def _leaf_ids(self, X):
        out = np.zeros(len(X), dtype=int)
        stack = [(0, np.arange(len(X)))]
        while stack:
            node, idx = stack.pop()
            if self.feature[node] == -1:
                out[idx] = node
                continue
            m = X[idx, self.feature[node]] <= self.threshold[node]
            if m.any(): stack.append((self.left[node], idx[m]))
            if (~m).any(): stack.append((self.right[node], idx[~m]))
        return out

    def predict_proba(self, X):
        c = self.counts_[self._leaf_ids(X)]
        return c / c.sum(1, keepdims=True)

    def predict(self, X):
        return self.predict_proba(X).argmax(1)


class BaggedTrees:
    """Bagging (bootstrap aggregating): each tree is trained on a bootstrap resample of the training
    set (n rows drawn WITH replacement); predictions are the average of the trees' class probabilities.

    max_features=None -> plain bagging (trees see all features at every split).
    Rows a given tree did not draw are its "out-of-bag" rows; scoring each row only with the trees
    that never saw it gives a free validation estimate, stored in `oob_score_`.
    """
    def __init__(self, n_trees=50, max_depth=None, min_samples_leaf=1, max_features=None, seed=0):
        self.n_trees, self.max_depth, self.min_samples_leaf = n_trees, max_depth, min_samples_leaf
        self.max_features, self.seed = max_features, seed

    def fit(self, X, y, n_classes=None):
        rng = np.random.default_rng(self.seed)
        n = len(X)
        self.k = n_classes or int(y.max()) + 1
        self.trees = []
        oob_sum, oob_cnt = np.zeros((n, self.k)), np.zeros(n)
        for _ in range(self.n_trees):
            boot = rng.integers(0, n, n)                      # bootstrap sample (with replacement)
            oob = np.setdiff1d(np.arange(n), boot)            # rows this tree never saw
            tree = DecisionTree(self.max_depth, self.min_samples_leaf, max_features=self.max_features,
                                seed=int(rng.integers(1 << 30)))
            tree.fit(X[boot], y[boot], n_classes=self.k)
            self.trees.append(tree)
            if len(oob):
                oob_sum[oob] += tree.predict_proba(X[oob])
                oob_cnt[oob] += 1
        seen = oob_cnt > 0
        self.oob_score_ = float(np.mean(oob_sum[seen].argmax(1) == y[seen]))
        self.importances_ = np.mean([t.importances_ for t in self.trees], axis=0)
        return self

    def predict_proba(self, X):
        return np.mean([t.predict_proba(X) for t in self.trees], axis=0)

    def predict(self, X):
        return self.predict_proba(X).argmax(1)

    def staged_predict_proba(self, X):
        """Yield the ensemble's probabilities using the first 1, 2, ..., n_trees trees (for size curves)."""
        total = 0.0
        for i, t in enumerate(self.trees, start=1):
            total = total + t.predict_proba(X)
            yield total / i


class RandomForest(BaggedTrees):
    """Bagging + a random subset of features considered at every split (decorrelates the trees)."""
    def __init__(self, n_trees=50, max_depth=None, min_samples_leaf=1, max_features="sqrt", seed=0):
        super().__init__(n_trees, max_depth, min_samples_leaf, max_features, seed)


class AdaBoost:
    """Multi-class AdaBoost (SAMME) with shallow decision trees as weak learners.

    Round m: fit a tree on the weighted training set, compute its weighted error `err`, give it a vote
    weight alpha = lr * (log((1-err)/err) + log(K-1)), then multiply the weight of every misclassified
    sample by exp(alpha) so the next tree concentrates on them. Prediction = weighted vote of all trees.
    (The log(K-1) term is what lets a weak learner help with K classes: it only needs err < 1 - 1/K.)
    """
    def __init__(self, n_estimators=100, max_depth=3, learning_rate=1.0, seed=0):
        self.n_estimators, self.max_depth, self.learning_rate, self.seed = n_estimators, max_depth, learning_rate, seed

    def fit(self, X, y, n_classes=None):
        n = len(X)
        K = self.k = n_classes or int(y.max()) + 1
        w = np.full(n, 1.0 / n)
        self.trees, self.alphas, self.errors_ = [], [], []
        for m in range(self.n_estimators):
            tree = DecisionTree(max_depth=self.max_depth, seed=self.seed + m).fit(X, y, n_classes=K, sample_weight=w)
            miss = tree.predict(X) != y
            err = float(w[miss].sum() / w.sum())
            if err >= 1.0 - 1.0 / K:                          # no better than random guessing: stop
                if not self.trees:                            # keep at least one learner
                    self.trees.append(tree); self.alphas.append(1.0); self.errors_.append(err)
                break
            alpha = self.learning_rate * (np.log((1.0 - err) / max(err, 1e-10)) + np.log(K - 1))
            self.trees.append(tree); self.alphas.append(alpha); self.errors_.append(err)
            if err <= 1e-10:                                  # perfect weak learner: nothing left to fix
                break
            w = w * np.exp(alpha * miss)
            w /= w.sum()
            w = np.maximum(w, np.finfo(float).eps)            # floor tiny weights (avoids underflow / noise)
            w /= w.sum()
        self.alphas = np.array(self.alphas)
        self.importances_ = np.average([t.importances_ for t in self.trees], axis=0, weights=np.maximum(self.alphas, 1e-12))
        return self

    def decision_scores(self, X):
        S = np.zeros((len(X), self.k))
        for t, a in zip(self.trees, self.alphas):
            S[np.arange(len(X)), t.predict(X)] += a
        return S

    def predict(self, X):
        return self.decision_scores(X).argmax(1)

    def staged_predict(self, X):
        """Yield the predictions using the first 1, 2, ... rounds (for rounds-vs-score curves)."""
        S = np.zeros((len(X), self.k))
        rows = np.arange(len(X))
        for t, a in zip(self.trees, self.alphas):
            S[rows, t.predict(X)] += a
            yield S.argmax(1)
