"""Metal-family merge test: are the confusions a label problem or a model problem?

Merges metal, heavy-metal and hard-rock into one class ("metal-family", 12 -> 10 classes), then compares,
for every model, two ways of getting a 10-class answer:
    collapsed : train on the 12 original labels, then map each prediction to its family (confusion
                *inside* the family is forgiven)
    merged    : train directly on the 10 merged labels
It also reports how the other 9 genres' F1 changes. (Scores on the 10-class problem are NOT comparable to
12-class scores: fewer classes and a bigger majority class make it easier. Compare collapsed vs. merged.)

Usage (from the project root):
    python3 run_merge.py --csv data/dataset.csv --seeds 3
    python3 run_merge.py --csv data/dataset.csv --seeds 3 --models majority softmax tree forest   # faster

Outputs (in --out, default results/): merge_results.csv, merge_comparison.png
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data import load_and_clean, FEATURES
from src.metrics import accuracy, macro_f1, confusion_matrix, per_class_prf
from src.models_zoo import ALL_MODELS, NICE, make_split, fit_predict

ORDER = ["classical", "jazz", "blues", "country", "pop", "hip-hop", "reggae",
         "house", "techno", "hard-rock", "metal", "heavy-metal"]
FAMILY = ("metal", "heavy-metal", "hard-rock")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--models", nargs="+", default=ALL_MODELS)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    df, _ = load_and_clean(a.csv)
    classes = [g for g in ORDER if g in set(df["track_genre"])]
    others = [c for c in classes if c not in FAMILY]
    merged = others + ["metal-family"]
    map12 = np.array([merged.index("metal-family") if c in FAMILY else merged.index(c) for c in classes])
    kA, kB = len(classes), len(merged)
    yA = df["track_genre"].map({c: i for i, c in enumerate(classes)}).values
    yB = map12[yA]
    X = df[FEATURES].values.astype(float)
    print(f"{kA} classes -> {kB} classes; metal-family has {int((yB == kB - 1).sum())} of {len(yB)} tracks "
          f"({(yB == kB - 1).mean():.1%})")

    recs = []
    for split in ("random", "artist-grouped"):
        for seed in range(a.seeds):
            tr, va, te = make_split(df, yA, split, seed)
            for m in a.models:
                pA = fit_predict(m, X, yA, tr, te, kA, seed)
                pB = fit_predict(m, X, yB, tr, te, kB, seed)
                pC = map12[pA]
                f1C = per_class_prf(confusion_matrix(yB[te], pC, kB))[2]
                f1M = per_class_prf(confusion_matrix(yB[te], pB, kB))[2]
                recs.append(dict(
                    split=split, seed=seed, model=NICE[m],
                    acc_12class=accuracy(yA[te], pA), f1_12class=macro_f1(yA[te], pA, kA),
                    acc_collapsed=accuracy(yB[te], pC), f1_collapsed=f1C.mean(),
                    acc_merged=accuracy(yB[te], pB), f1_merged=f1M.mean(),
                    other9_f1_collapsed=f1C[:-1].mean(), other9_f1_merged=f1M[:-1].mean(),
                    family_f1_collapsed=f1C[-1], family_f1_merged=f1M[-1]))
            print(f"  [{split}] seed {seed} done", flush=True)

    res = pd.DataFrame(recs)
    agg = res.groupby(["split", "model"], sort=False).agg(["mean", "std"]).drop(columns="seed", level=0)
    agg.columns = [f"{c}_{s}" for c, s in agg.columns]
    agg.round(4).to_csv(os.path.join(a.out, "merge_results.csv"))

    for split in ("random", "artist-grouped"):
        g = res[res.split == split].groupby("model", sort=False).mean(numeric_only=True)
        print(f"\n=== {split} split (mean over {a.seeds} seeds) ===")
        print(f"{'model':26s}{'12-class':>14s}{'collapsed->10':>16s}{'trained on 10':>16s}"
              f"{'other-9 F1':>20s}{'family F1':>20s}")
        print(f"{'':26s}{'acc / F1':>14s}{'acc / F1':>16s}{'acc / F1':>16s}"
              f"{'collapsed->merged':>20s}{'collapsed->merged':>20s}")
        for name, r in g.iterrows():
            print(f"{name:26s}{r.acc_12class:7.3f}/{r.f1_12class:.3f}{r.acc_collapsed:9.3f}/{r.f1_collapsed:.3f}"
                  f"{r.acc_merged:9.3f}/{r.f1_merged:.3f}"
                  f"{r.other9_f1_collapsed:12.3f} ->{r.other9_f1_merged:.3f}"
                  f"{r.family_f1_collapsed:12.3f} ->{r.family_f1_merged:.3f}")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    names = [NICE[m] for m in a.models]
    x = np.arange(len(names)); w = 0.38
    for c, split in enumerate(("random", "artist-grouped")):
        g = res[res.split == split].groupby("model", sort=False)
        for r_i, (kind, label) in enumerate((("acc", "accuracy"), ("f1", "macro-F1"))):
            ax = axes[r_i, c]
            for off, tag, col in ((-w / 2, "collapsed", "#b25c2b"), (w / 2, "merged", "#2b5c9e")):
                mu = g[f"{kind}_{tag}"].mean().reindex(names); sd = g[f"{kind}_{tag}"].std().reindex(names)
                ax.bar(x + off, mu.values, w, yerr=sd.values, capsize=3, color=col,
                       label="trained on 12, predictions merged" if tag == "collapsed" else "trained on merged labels")
            ax.set_title(f"{split} split"); ax.set_ylabel(f"10-class {label}"); ax.grid(axis="y", alpha=.3)
    axes[0, 0].legend(fontsize=8)
    for ax in axes[1]:
        ax.set_xticks(x); ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    fig.suptitle("Metal-family merge: is the confusion inside the family, or does it hurt other genres too?")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "merge_comparison.png"), dpi=200); plt.close(fig)
    print(f"\nSaved to {a.out}/")
