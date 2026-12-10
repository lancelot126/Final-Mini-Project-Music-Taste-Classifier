"""Final comparison: every model, both split types, many seeds, with paired comparisons.

Models (all use the SAME splits for a given seed, so differences are paired):
  majority            always predict the most common training genre (floor)
  nearest centroid    predict the genre whose average (standardized) feature vector is closest (simple baseline)
  softmax (default)   our softmax regression, lr 0.1, 100 epochs, batch 256, L2 1e-3
  softmax (tuned)     same, with (lr, L2) chosen on the validation set from a 3 x 3 grid
  tree (val depth)    our decision tree, depth chosen on the validation set
  tree (unlimited)    our decision tree, grown until pure
  bagged trees        our bagging of unlimited trees
  random forest       our bagging + random feature subsets (sqrt(d) per split)
  AdaBoost            our SAMME AdaBoost, depth-5 trees, 150 rounds

Usage (from the project root):
    python3 run_final.py --csv data/dataset.csv --seeds 10                  # ~25 minutes
    python3 run_final.py --csv data/dataset.csv --seeds 10 --n-trees 50     # faster
    python3 run_final.py --csv data/dataset.csv --seeds 10 --resume         # continue an interrupted run
    python3 run_final.py --csv data/dataset.csv --skip bagging adaboost     # leave models out

Results are saved after every (split, seed), so an interrupted run is not lost. Use identical options when
resuming. Outputs (in --out, default results/): final_raw.csv, final_results.csv, final_paired.csv,
final_gap.csv, final_model_comparison.png, final_gap.png
"""
import argparse, os, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data import load_and_clean, FEATURES, DEFAULT_GENRES, Standardizer
from src.metrics import confusion_matrix, per_class_prf
from src.softmax_regression import SoftmaxRegression
from src.decision_tree import DecisionTree, BaggedTrees, RandomForest, AdaBoost
from src.models_zoo import make_split

LABEL = {"majority": "majority", "centroid": "nearest centroid", "softmax": "softmax (default)",
         "softmax_tuned": "softmax (tuned)", "tree": "tree (val depth)", "tree_unlimited": "tree (unlimited)",
         "bagging": "bagged trees", "forest": "random forest", "adaboost": "AdaBoost"}
HP = dict(lr=0.1, epochs=100, batch_size=256, l2=1e-3)
DEPTHS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 40]
SPLITS = ("random", "artist-grouped")
# (model A, model B, description): paired difference A - B, per seed
COMPARISONS = [("forest", "softmax", "random forest - softmax"),
               ("forest", "bagging", "random forest - bagged trees"),
               ("forest", "tree", "random forest - tree (val depth)"),
               ("bagging", "tree", "bagged trees - tree (val depth)"),
               ("adaboost", "forest", "AdaBoost - random forest"),
               ("softmax", "tree", "softmax - tree (val depth)"),
               ("softmax_tuned", "softmax", "softmax (tuned) - softmax (default)"),
               ("softmax", "centroid", "softmax - nearest centroid"),
               ("tree", "tree_unlimited", "tree (val depth) - tree (unlimited)")]
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093,
        20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048,
        29: 2.045, 30: 2.042}


def metrics(y, p, k):
    cm = confusion_matrix(y, p, k)
    prec, rec, f1 = per_class_prf(cm)
    return dict(accuracy=float(np.trace(cm) / cm.sum()), macro_f1=float(f1.mean()),
                macro_precision=float(prec.mean()), macro_recall=float(rec.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--n-trees", type=int, default=100)
    ap.add_argument("--skip", nargs="*", default=[], choices=list(LABEL))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    P = lambda f: os.path.join(a.out, f)
    active = [m for m in LABEL if m not in a.skip]

    df, _ = load_and_clean(a.csv)
    classes = [g for g in DEFAULT_GENRES if g in set(df["track_genre"])]
    k = len(classes)
    y = df["track_genre"].map({c: i for i, c in enumerate(classes)}).values
    X = df[FEATURES].values.astype(float)

    rows, done = [], set()
    if a.resume and os.path.exists(P("final_raw.csv")):
        old = pd.read_csv(P("final_raw.csv"))
        rows = old.to_dict("records")
        done = set(zip(old["split"], old["seed"]))
        print(f"resuming: {len(done)} (split, seed) runs already done")

    t_start = time.time()
    for seed in range(a.seeds):
        for split in SPLITS:
            if (split, seed) in done:
                continue
            tr, va, te = make_split(df, y, split, seed)
            Xs = Standardizer().fit(X[tr]).transform(X)
            new = []

            def rec(key, pred, secs, extra="", extra_num=np.nan):
                new.append(dict(split=split, seed=seed, key=key, model=LABEL[key], fit_seconds=secs,
                                extra=extra, extra_num=extra_num, **metrics(y[te], pred, k)))

            if "majority" in active:
                rec("majority", np.full(len(te), np.bincount(y[tr], minlength=k).argmax()), 0.0)

            if "centroid" in active:
                t0 = time.time()
                C = np.full((k, X.shape[1]), np.inf)
                for c in range(k):
                    if (y[tr] == c).any():
                        C[c] = Xs[tr][y[tr] == c].mean(0)
                with np.errstate(invalid="ignore"):
                    pred = ((Xs[te][:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
                rec("centroid", pred, time.time() - t0)

            if "softmax" in active:
                t0 = time.time()
                m = SoftmaxRegression(seed=seed, **HP).fit(Xs[tr], y[tr], n_classes=k)
                rec("softmax", m.predict(Xs[te]), time.time() - t0)

            if "softmax_tuned" in active:
                t0, best = time.time(), None
                for lr in (0.03, 0.1, 0.3):
                    for l2 in (1e-4, 1e-3, 1e-2):
                        m = SoftmaxRegression(seed=seed, **{**HP, "lr": lr, "l2": l2}).fit(Xs[tr], y[tr], n_classes=k)
                        v = metrics(y[va], m.predict(Xs[va]), k)["macro_f1"]
                        if best is None or v > best[0]:
                            best = (v, lr, l2, m.predict(Xs[te]))
                rec("softmax_tuned", best[3], time.time() - t0, extra=f"lr={best[1]}, L2={best[2]:g}")

            if "tree" in active or "tree_unlimited" in active:
                t_sweep, best, unl = 0.0, None, None
                for d in DEPTHS:
                    t0 = time.time()
                    tree = DecisionTree(max_depth=d, seed=seed).fit(X[tr], y[tr], n_classes=k)
                    dt = time.time() - t0
                    t_sweep += dt
                    v = metrics(y[va], tree.predict(X[va]), k)["macro_f1"]
                    if best is None or v > best[0]:
                        best = (v, d, tree.predict(X[te]))
                    if d == 40:
                        unl = (tree.predict(X[te]), dt, tree.depth_)
                if "tree" in active:
                    rec("tree", best[2], t_sweep, extra=f"depth {best[1]}", extra_num=best[1])
                if "tree_unlimited" in active:
                    rec("tree_unlimited", unl[0], unl[1], extra=f"depth {unl[2]}", extra_num=unl[2])

            for key, cls, kw in (("bagging", BaggedTrees, {}), ("forest", RandomForest, {})):
                if key in active:
                    t0 = time.time()
                    ens = cls(n_trees=a.n_trees, seed=seed, **kw).fit(X[tr], y[tr], n_classes=k)
                    rec(key, ens.predict(X[te]), time.time() - t0, extra=f"OOB acc {ens.oob_score_:.3f}",
                        extra_num=ens.oob_score_)

            if "adaboost" in active:
                t0 = time.time()
                ada = AdaBoost(n_estimators=150, max_depth=5, seed=seed).fit(X[tr], y[tr], n_classes=k)
                rec("adaboost", ada.predict(X[te]), time.time() - t0)

            rows += new
            pd.DataFrame(rows).to_csv(P("final_raw.csv"), index=False)     # save after every (split, seed)
            print(f"  seed {seed} [{split}] done   ({(time.time() - t_start) / 60:.1f} min elapsed)", flush=True)

    raw = pd.DataFrame(rows)
    raw = raw[raw["seed"] < a.seeds]
    n_seeds = raw["seed"].nunique()

    # ------------------------------------------------------------------ results table
    num = ["accuracy", "macro_f1", "macro_precision", "macro_recall", "fit_seconds"]
    g = raw.groupby(["split", "model"], sort=False)
    mean, std = g[num].mean(), g[num].std(ddof=0).add_suffix("_std")
    res = pd.concat([mean, std], axis=1)
    res["note"] = ""
    for (split, model), sub in g:
        if model == LABEL["tree"] or model == LABEL["tree_unlimited"]:
            res.loc[(split, model), "note"] = f"mean depth {sub['extra_num'].mean():.1f}"
        elif model in (LABEL["bagging"], LABEL["forest"]):
            res.loc[(split, model), "note"] = f"OOB acc {sub['extra_num'].mean():.3f}"
        elif model == LABEL["softmax_tuned"]:
            res.loc[(split, model), "note"] = sub["extra"].value_counts().index[0]
    res.round(4).to_csv(P("final_results.csv"))
    print(f"\n==================== FINAL RESULTS ({n_seeds} seeds; mean ± std) ====================")
    for split in SPLITS:
        print(f"\n--- {split} split ---")
        print(f"{'model':20s}{'accuracy':>16s}{'macro-F1':>16s}{'macro-P':>9s}{'macro-R':>9s}{'fit(s)':>8s}  note")
        for model, r in res.loc[split].iterrows():
            print(f"{model:20s}{r.accuracy:9.3f}±{r.accuracy_std:.3f}{r.macro_f1:9.3f}±{r.macro_f1_std:.3f}"
                  f"{r.macro_precision:9.3f}{r.macro_recall:9.3f}{r.fit_seconds:8.1f}  {r.note}")

    # ------------------------------------------------------------------ paired comparisons
    prow = []
    for split in SPLITS:
        for ka, kb, desc in COMPARISONS:
            if ka in a.skip or kb in a.skip:
                continue
            sa = raw[(raw.split == split) & (raw.key == ka)].set_index("seed")
            sb = raw[(raw.split == split) & (raw.key == kb)].set_index("seed")
            for metric in ("accuracy", "macro_f1"):
                d = (sa[metric] - sb[metric]).dropna()
                n = len(d)
                ci = T975.get(n - 1, 1.96) * d.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
                prow.append(dict(split=split, comparison=desc, metric=metric, mean_diff=d.mean(),
                                 ci95_halfwidth=ci, seeds_A_wins=int((d > 0).sum()), n_seeds=n))
    pdf = pd.DataFrame(prow)
    pdf.round(4).to_csv(P("final_paired.csv"), index=False)
    print("\n==================== PAIRED COMPARISONS (A - B, per seed) ====================")
    print("Positive = A better. 'wins' = seeds where A beat B. Interval = mean ± 95% t-interval over seeds.")
    print("CAUTION: seeds reuse the same 7.8k tracks, so these intervals are optimistic (narrower than the truth).")
    for split in SPLITS:
        print(f"\n--- {split} split ---")
        print(f"{'comparison':40s}{'accuracy diff':>22s}{'wins':>7s}{'macro-F1 diff':>22s}{'wins':>7s}")
        for _, grp in pdf[pdf.split == split].groupby("comparison", sort=False):
            acc = grp[grp.metric == "accuracy"].iloc[0]; f1 = grp[grp.metric == "macro_f1"].iloc[0]
            print(f"{grp.comparison.iloc[0]:40s}{acc.mean_diff:+11.3f} ±{acc.ci95_halfwidth:.3f}"
                  f"{acc.seeds_A_wins:4d}/{acc.n_seeds:<2d}{f1.mean_diff:+11.3f} ±{f1.ci95_halfwidth:.3f}"
                  f"{f1.seeds_A_wins:4d}/{f1.n_seeds:<2d}")

    # ------------------------------------------------------------------ generalization gap
    gap_rows = []
    for key in active:
        sub = raw[raw.key == key]
        r = sub[sub.split == "random"].set_index("seed"); gp = sub[sub.split == "artist-grouped"].set_index("seed")
        for metric in ("accuracy", "macro_f1"):
            d = (r[metric] - gp[metric]).dropna()
            gap_rows.append(dict(model=LABEL[key], metric=metric, gap_mean=d.mean(), gap_std=d.std(ddof=0)))
    gdf = pd.DataFrame(gap_rows)
    gdf.round(4).to_csv(P("final_gap.csv"), index=False)
    print("\n==================== RANDOM-SPLIT SCORE MINUS ARTIST-GROUPED SCORE (per seed) ====================")
    print("Larger = more of the random-split score disappears when artists are held out.")
    print("(The 'majority' row is just noise: its gap reflects different test genre mixes, not leakage.)")
    print(f"{'model':20s}{'accuracy gap':>16s}{'macro-F1 gap':>16s}")
    for key in active:
        ga = gdf[(gdf.model == LABEL[key]) & (gdf.metric == "accuracy")].iloc[0]
        gf = gdf[(gdf.model == LABEL[key]) & (gdf.metric == "macro_f1")].iloc[0]
        print(f"{LABEL[key]:20s}{ga.gap_mean:+9.3f}±{ga.gap_std:.3f}{gf.gap_mean:+9.3f}±{gf.gap_std:.3f}")

    # ------------------------------------------------------------------ figures
    names = [LABEL[m] for m in active]
    x, w = np.arange(len(names)), 0.38
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharex=True)
    for ax, (metric, title) in zip(axes, (("accuracy", "Test accuracy"), ("macro_f1", "Test macro-F1"))):
        for off, split, col in ((-w / 2, "random", "#2b5c9e"), (w / 2, "artist-grouped", "#b25c2b")):
            ax.bar(x + off, res.loc[split][metric].reindex(names), w, yerr=res.loc[split][f"{metric}_std"].reindex(names),
                   capsize=3, color=col, label=f"{split} split")
        ax.set_xticks(x); ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
        ax.set_title(title); ax.grid(axis="y", alpha=.3)
    axes[0].legend()
    fig.suptitle(f"All models, both splits (mean ± std over {n_seeds} seeds)")
    fig.tight_layout(); fig.savefig(P("final_model_comparison.png"), dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ga = gdf[gdf.metric == "accuracy"].set_index("model").reindex(names)
    ax.bar(x, ga.gap_mean, yerr=ga.gap_std, capsize=3, color="#2b5c9e")
    ax.axhline(0, color="k", lw=.8)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("accuracy: random split minus artist-grouped split"); ax.grid(axis="y", alpha=.3)
    ax.set_title("How much accuracy disappears when artists are held out?")
    fig.tight_layout(); fig.savefig(P("final_gap.png"), dpi=200); plt.close(fig)
    print(f"\nSaved to {a.out}/   (total {(time.time() - t_start) / 60:.1f} min)")


if __name__ == "__main__":
    main()
