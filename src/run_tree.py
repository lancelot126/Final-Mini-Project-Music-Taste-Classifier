"""Decision tree experiments: depth sweep, validation-selected depth, comparison with softmax and baselines.

Usage (from the project root):
    python3 run_tree.py --csv data/dataset.csv --seeds 5            # add --ensembles for bagging and random forest rows

Outputs (in --out, default results/):
    tree_depth_sweep.png          train vs. validation score as depth grows (both splits)
    tree_results.csv              mean/std of every model under both splits
    tree_feature_importance.csv   which features the chosen trees split on
"""
import argparse, os, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data import load_and_clean, FEATURES, DEFAULT_GENRES, random_split, group_split, Standardizer
from src.metrics import accuracy, macro_f1
from src.softmax_regression import SoftmaxRegression
from src.decision_tree import DecisionTree, BaggedTrees, RandomForest

DEPTHS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 40]    # 40 ~ "unlimited" for this dataset


def make_split(df, y, split, seed):
    if split == "random":
        return random_split(y, seed=seed)
    return group_split(df["primary_artist"].values, seed=seed)


def score(y, p, k):
    return accuracy(y, p), macro_f1(y, p, k)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--ensembles", "--forest", dest="ensembles", action="store_true",
                    help="also evaluate 50-tree bagging and a 50-tree random forest")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    df, _ = load_and_clean(a.csv)
    classes = [g for g in DEFAULT_GENRES if g in set(df["track_genre"])]
    k = len(classes)
    y = df["track_genre"].map({c: i for i, c in enumerate(classes)}).values
    X = df[FEATURES].values.astype(float)      # trees do not need feature scaling

    rows, sweeps, importances = [], {}, {}
    for split in ("random", "artist-grouped"):
        sweep = {d: [] for d in DEPTHS}        # per depth: (train_acc, val_acc, val_f1) per seed
        res = {}
        imps = []
        for seed in range(a.seeds):
            tr, va, te = make_split(df, y, split, seed)

            maj = np.bincount(y[tr], minlength=k).argmax()
            res.setdefault("majority", []).append(score(y[te], np.full(len(te), maj), k) + (0.0, np.nan))

            sc = Standardizer().fit(X[tr])
            t0 = time.time()
            sm = SoftmaxRegression(lr=0.1, epochs=100, batch_size=256, l2=1e-3, seed=seed)
            sm.fit(sc.transform(X[tr]), y[tr], n_classes=k)
            res.setdefault("softmax (ours)", []).append(
                score(y[te], sm.predict(sc.transform(X[te])), k) + (time.time() - t0, np.nan))

            fitted = {}
            for d in DEPTHS:
                t0 = time.time()
                tree = DecisionTree(max_depth=d, seed=seed).fit(X[tr], y[tr], n_classes=k)
                fit_time = time.time() - t0
                fitted[d] = (tree, fit_time)
                sweep[d].append((accuracy(y[tr], tree.predict(X[tr])),
                                 accuracy(y[va], tree.predict(X[va])),
                                 macro_f1(y[va], tree.predict(X[va]), k)))
            # choose depth by validation macro-F1 (never by the test set)
            best_d = max(DEPTHS, key=lambda d: sweep[d][-1][2])
            tree, ft = fitted[best_d]
            res.setdefault("tree (depth chosen on val)", []).append(
                score(y[te], tree.predict(X[te]), k) + (ft, best_d))
            imps.append(tree.importances_)
            tree, ft = fitted[40]
            res.setdefault("tree (unlimited depth)", []).append(
                score(y[te], tree.predict(X[te]), k) + (ft, tree.depth_))

            if a.ensembles:
                for name, cls in (("bagged trees (50)", BaggedTrees), ("random forest (50)", RandomForest)):
                    t0 = time.time()
                    ens = cls(n_trees=50, seed=seed).fit(X[tr], y[tr], n_classes=k)
                    res.setdefault(name, []).append(
                        score(y[te], ens.predict(X[te]), k) + (time.time() - t0, np.nan))
            print(f"  [{split}] seed {seed} done (chosen depth {best_d})", flush=True)

        sweeps[split] = {d: np.array(v) for d, v in sweep.items()}
        importances[split] = np.mean(imps, axis=0)
        for name, v in res.items():
            v = np.array(v, dtype=float)
            rows.append(dict(split=split, model=name,
                             accuracy_mean=v[:, 0].mean(), accuracy_std=v[:, 0].std(),
                             macroF1_mean=v[:, 1].mean(), macroF1_std=v[:, 1].std(),
                             fit_seconds=v[:, 2].mean(), depth_or_size=np.nanmean(v[:, 3]) if not np.all(np.isnan(v[:, 3])) else np.nan))

    out = pd.DataFrame(rows)
    out.round(4).to_csv(os.path.join(a.out, "tree_results.csv"), index=False)
    print(f"\n{'split':16s}{'model':30s}{'accuracy':>16s}{'macro-F1':>16s}{'fit(s)':>9s}{'depth':>7s}")
    for r in rows:
        dep = "" if np.isnan(r["depth_or_size"]) else f"{r['depth_or_size']:.1f}"
        print(f"{r['split']:16s}{r['model']:30s}{r['accuracy_mean']:9.3f}±{r['accuracy_std']:.3f}"
              f"{r['macroF1_mean']:9.3f}±{r['macroF1_std']:.3f}{r['fit_seconds']:9.2f}{dep:>7s}")

    imp = pd.DataFrame(importances, index=FEATURES).round(4).sort_values("random", ascending=False)
    imp.to_csv(os.path.join(a.out, "tree_feature_importance.csv"))
    print("\nFeature importance of the validation-selected tree (share of total impurity decrease):")
    print(imp.to_string())

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, split in zip(axes, sweeps):
        s = sweeps[split]
        tr_m = [s[d][:, 0].mean() for d in DEPTHS]
        va_m = [s[d][:, 1].mean() for d in DEPTHS]
        va_s = [s[d][:, 1].std() for d in DEPTHS]
        ax.plot(DEPTHS, tr_m, "o-", label="train accuracy", color="#b25c2b")
        ax.errorbar(DEPTHS, va_m, yerr=va_s, fmt="o-", label="validation accuracy", color="#2b5c9e", capsize=3)
        ax.set_xscale("log"); ax.set_xticks(DEPTHS); ax.set_xticklabels(DEPTHS, fontsize=8)
        ax.set_xlabel("max_depth (40 = unlimited)"); ax.set_title(f"{split} split"); ax.grid(alpha=.3)
    axes[0].set_ylabel("accuracy"); axes[0].legend()
    fig.suptitle("Decision tree: depth vs. train / validation accuracy (mean ± std over seeds)")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "tree_depth_sweep.png"), dpi=200); plt.close(fig)
    print(f"\nSaved figures and CSVs to {a.out}/")
