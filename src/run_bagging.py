"""Bagging experiments: how does ensemble size affect accuracy, and does bagging beat a single tree?

Compares, under both split types:
    * one unlimited-depth tree
    * bagged trees   (bootstrap resampling only)
    * random forest  (bootstrap + random feature subsets)
Trees are independent, so we train max-trees once and evaluate using only the first m of them.

Usage (from the project root):
    python3 run_bagging.py --csv data/dataset.csv --seeds 3 --max-trees 100

Outputs (in --out, default results/): bagging_curve.png, bagging_results.csv
"""
import argparse, os, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data import load_and_clean, FEATURES, DEFAULT_GENRES, random_split, group_split
from src.metrics import accuracy, macro_f1
from src.decision_tree import DecisionTree, BaggedTrees, RandomForest

CHECKPOINTS = [1, 2, 5, 10, 20, 35, 50, 75, 100, 150, 200]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--max-trees", type=int, default=100)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    checks = [c for c in CHECKPOINTS if c <= a.max_trees]

    df, _ = load_and_clean(a.csv)
    classes = [g for g in DEFAULT_GENRES if g in set(df["track_genre"])]
    k = len(classes)
    y = df["track_genre"].map({c: i for i, c in enumerate(classes)}).values
    X = df[FEATURES].values.astype(float)

    curves, summary = {}, []
    for split in ("random", "artist-grouped"):
        single, oob = [], {"bagged trees": [], "random forest": []}
        runs = {"bagged trees": [], "random forest": []}
        times = {"bagged trees": [], "random forest": []}
        for seed in range(a.seeds):
            tr, va, te = (random_split(y, seed=seed) if split == "random"
                          else group_split(df["primary_artist"].values, seed=seed))
            tree = DecisionTree(seed=seed).fit(X[tr], y[tr], n_classes=k)
            p = tree.predict(X[te])
            single.append((accuracy(y[te], p), macro_f1(y[te], p, k)))
            for name, cls in (("bagged trees", BaggedTrees), ("random forest", RandomForest)):
                t0 = time.time()
                ens = cls(n_trees=a.max_trees, seed=seed).fit(X[tr], y[tr], n_classes=k)
                times[name].append(time.time() - t0)
                oob[name].append(ens.oob_score_)
                row = []
                for i, P in enumerate(ens.staged_predict_proba(X[te]), start=1):
                    if i in checks:
                        pred = P.argmax(1)
                        row.append((accuracy(y[te], pred), macro_f1(y[te], pred, k)))
                runs[name].append(row)
            print(f"  [{split}] seed {seed} done", flush=True)
        curves[split] = {"single": np.array(single), **{n: np.array(v) for n, v in runs.items()}}
        s = np.array(single)
        summary.append(dict(split=split, model="single tree (unlimited)", n_trees=1,
                            accuracy=s[:, 0].mean(), acc_std=s[:, 0].std(), macroF1=s[:, 1].mean(),
                            f1_std=s[:, 1].std(), oob_accuracy=np.nan, fit_seconds=np.nan))
        for name in runs:
            arr = np.array(runs[name])                      # (seeds, checkpoints, 2)
            summary.append(dict(split=split, model=name, n_trees=a.max_trees,
                                accuracy=arr[:, -1, 0].mean(), acc_std=arr[:, -1, 0].std(),
                                macroF1=arr[:, -1, 1].mean(), f1_std=arr[:, -1, 1].std(),
                                oob_accuracy=np.mean(oob[name]), fit_seconds=np.mean(times[name])))

    out = pd.DataFrame(summary)
    out.round(4).to_csv(os.path.join(a.out, "bagging_results.csv"), index=False)
    print(f"\n{'split':16s}{'model':26s}{'trees':>6s}{'accuracy':>16s}{'macro-F1':>16s}{'OOB acc':>9s}{'fit(s)':>8s}")
    for r in summary:
        oobs = "" if np.isnan(r["oob_accuracy"]) else f"{r['oob_accuracy']:.3f}"
        fs = "" if np.isnan(r["fit_seconds"]) else f"{r['fit_seconds']:.1f}"
        print(f"{r['split']:16s}{r['model']:26s}{r['n_trees']:6d}{r['accuracy']:9.3f}±{r['acc_std']:.3f}"
              f"{r['macroF1']:9.3f}±{r['f1_std']:.3f}{oobs:>9s}{fs:>8s}")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    colors = {"bagged trees": "#2b5c9e", "random forest": "#2b9e5c"}
    for c, split in enumerate(curves):
        for r_i, (metric, label) in enumerate(((0, "accuracy"), (1, "macro-F1"))):
            ax = axes[r_i, c]
            for name in ("bagged trees", "random forest"):
                arr = curves[split][name][:, :, metric]
                ax.errorbar(checks, arr.mean(0), yerr=arr.std(0), fmt="o-", capsize=3,
                            label=name, color=colors[name])
            ax.axhline(curves[split]["single"][:, metric].mean(), color="#b25c2b", ls="--",
                       label="single unlimited tree")
            ax.set_xscale("log"); ax.grid(alpha=.3)
            ax.set_title(f"{split} split"); ax.set_ylabel(f"test {label}")
            if r_i == 1: ax.set_xlabel("number of trees in ensemble")
    axes[0, 0].legend()
    fig.suptitle("Bagging: test score vs. number of trees (mean ± std over seeds)")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "bagging_curve.png"), dpi=200); plt.close(fig)
    print(f"\nSaved to {a.out}/")
