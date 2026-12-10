"""AdaBoost experiments: how do boosting rounds and weak-learner depth affect accuracy?

Trains AdaBoost (SAMME) with decision trees of several depths as weak learners, under both split types,
and evaluates after 1, 2, 5, 10, ... rounds (the first m rounds of one fitted model).
If results/bagging_results.csv exists, the 100-tree random forest result is overlaid for comparison.

Usage (from the project root):
    python3 run_boosting.py --csv data/dataset.csv --seeds 3 --rounds 150

Outputs (in --out, default results/): boosting_curve.png, boosting_results.csv
"""
import argparse, os, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data import load_and_clean, FEATURES, DEFAULT_GENRES, random_split, group_split
from src.metrics import accuracy, macro_f1
from src.decision_tree import AdaBoost

CHECKPOINTS = [1, 2, 5, 10, 20, 50, 100, 150, 200, 300]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=150)
    ap.add_argument("--depths", type=int, nargs="+", default=[1, 3, 5])
    ap.add_argument("--lr", type=float, default=1.0)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    checks = [c for c in CHECKPOINTS if c <= a.rounds]

    df, _ = load_and_clean(a.csv)
    classes = [g for g in DEFAULT_GENRES if g in set(df["track_genre"])]
    k = len(classes)
    y = df["track_genre"].map({c: i for i, c in enumerate(classes)}).values
    X = df[FEATURES].values.astype(float)

    rows, store = [], {}
    for split in ("random", "artist-grouped"):
        for depth in a.depths:
            runs, times, used, werr = [], [], [], []
            for seed in range(a.seeds):
                tr, va, te = (random_split(y, seed=seed) if split == "random"
                              else group_split(df["primary_artist"].values, seed=seed))
                t0 = time.time()
                ada = AdaBoost(n_estimators=a.rounds, max_depth=depth, learning_rate=a.lr, seed=seed)
                ada.fit(X[tr], y[tr], n_classes=k)
                times.append(time.time() - t0); used.append(len(ada.trees)); werr.append(np.mean(ada.errors_[-20:]))
                test_preds = list(ada.staged_predict(X[te]))
                train_preds = list(ada.staged_predict(X[tr]))
                row = []
                for c in checks:
                    i = min(c, len(test_preds)) - 1               # carry forward if boosting stopped early
                    row.append((accuracy(y[tr], train_preds[i]), accuracy(y[te], test_preds[i]),
                                macro_f1(y[te], test_preds[i], k)))
                runs.append(row)
                print(f"  [{split}] depth {depth} seed {seed} done ({len(ada.trees)} rounds used)", flush=True)
            arr = np.array(runs)                                  # (seeds, checkpoints, 3)
            store[(split, depth)] = arr
            for ci, c in enumerate(checks):
                rows.append(dict(split=split, weak_depth=depth, rounds=c,
                                 train_acc=arr[:, ci, 0].mean(),
                                 test_acc=arr[:, ci, 1].mean(), test_acc_std=arr[:, ci, 1].std(),
                                 test_f1=arr[:, ci, 2].mean(), test_f1_std=arr[:, ci, 2].std(),
                                 fit_seconds=np.mean(times), rounds_used=np.mean(used), late_weighted_err=np.mean(werr)))

    out = pd.DataFrame(rows)
    out.round(4).to_csv(os.path.join(a.out, "boosting_results.csv"), index=False)
    final = out[out["rounds"] == checks[-1]]
    print(f"\nAdaBoost after {checks[-1]} rounds")
    print(f"{'split':16s}{'weak depth':>11s}{'train acc':>11s}{'test acc':>16s}{'test macro-F1':>18s}{'fit(s)':>8s}{'rounds used':>12s}{'late wt.err':>12s}")
    for _, r in final.iterrows():
        print(f"{r['split']:16s}{int(r['weak_depth']):11d}{r['train_acc']:11.3f}"
              f"{r['test_acc']:9.3f}±{r['test_acc_std']:.3f}{r['test_f1']:11.3f}±{r['test_f1_std']:.3f}"
              f"{r['fit_seconds']:8.1f}{r['rounds_used']:12.0f}{r['late_weighted_err']:12.2f}")

    # optional overlay: random forest result from run_bagging.py
    rf = {}
    path = os.path.join(a.out, "bagging_results.csv")
    if os.path.exists(path):
        b = pd.read_csv(path)
        for _, r in b[b["model"] == "random forest"].iterrows():
            rf[r["split"]] = r["accuracy"]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    cmap = plt.get_cmap("viridis")
    for c, split in enumerate(("random", "artist-grouped")):
        for di, depth in enumerate(a.depths):
            arr = store[(split, depth)]
            col = cmap(di / max(1, len(a.depths) - 1) * 0.85)
            axes[0, c].errorbar(checks, arr[:, :, 1].mean(0), yerr=arr[:, :, 1].std(0), fmt="o-",
                                capsize=3, color=col, label=f"weak learner depth {depth}")
            axes[1, c].plot(checks, arr[:, :, 0].mean(0), "o-", color=col, label=f"depth {depth}")
        if split in rf:
            axes[0, c].axhline(rf[split], color="#2b9e5c", ls="--", label="random forest (100 trees)")
        axes[0, c].set_title(f"{split} split: TEST accuracy"); axes[1, c].set_title(f"{split} split: TRAIN accuracy")
        axes[0, c].set_ylabel("accuracy"); axes[1, c].set_ylabel("accuracy")
        axes[1, c].set_xlabel("boosting rounds")
        for r_i in (0, 1):
            axes[r_i, c].set_xscale("log"); axes[r_i, c].grid(alpha=.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("AdaBoost: accuracy vs. number of rounds, by weak-learner depth (mean ± std over seeds)")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "boosting_curve.png"), dpi=200); plt.close(fig)
    print(f"\nSaved to {a.out}/")
