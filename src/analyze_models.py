"""Error analysis for every model: confusion matrices, per-genre F1 side by side, and the metal-family check.

Usage (from the project root):
    python3 analyze_models.py --csv data/dataset.csv --seeds 3
    python3 analyze_models.py --csv data/dataset.csv --seeds 3 --models softmax tree forest   # faster

Outputs (in --out, default results/):
    confusion_models_<split>.png    one row-normalized confusion matrix per model
    per_genre_f1_models.png/.csv    per-genre F1 for every model, both splits
    metal_family.csv                how well each model tells metal / heavy-metal / hard-rock apart
Confusion counts are summed over seeds.
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data import load_and_clean, FEATURES
from src.metrics import confusion_matrix, per_class_prf
from src.models_zoo import ALL_MODELS, NICE, make_split, fit_predict

ORDER = ["classical", "jazz", "blues", "country", "pop", "hip-hop", "reggae",
         "house", "techno", "hard-rock", "metal", "heavy-metal"]
FAMILY = ("metal", "heavy-metal", "hard-rock")


def draw_cm(ax, cm, classes, title):
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes, fontsize=8)
    ax.set_title(title, fontsize=10)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if norm[i, j] >= 0.10:
                ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if norm[i, j] > 0.5 else "black")
    return im


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--models", nargs="+", default=[m for m in ALL_MODELS if m != "majority"])
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    df, _ = load_and_clean(a.csv)
    classes = [g for g in ORDER if g in set(df["track_genre"])]
    k = len(classes)
    y = df["track_genre"].map({c: i for i, c in enumerate(classes)}).values
    X = df[FEATURES].values.astype(float)
    fam = [classes.index(g) for g in FAMILY]
    hm = classes.index("heavy-metal")

    f1_rows, fam_rows = [], []
    for split in ("random", "artist-grouped"):
        cms = {m: np.zeros((k, k), dtype=int) for m in a.models}
        for seed in range(a.seeds):
            tr, va, te = make_split(df, y, split, seed)
            for m in a.models:
                cms[m] += confusion_matrix(y[te], fit_predict(m, X, y, tr, te, k, seed), k)
            print(f"  [{split}] seed {seed} done", flush=True)

        # --- confusion matrices
        n = len(a.models)
        rows_, cols_ = (n + 1) // 2, 2 if n > 1 else 1
        fig, axes = plt.subplots(rows_, cols_, figsize=(7.5 * cols_, 6.8 * rows_), squeeze=False)
        for ax, m in zip(axes.ravel(), a.models):
            im = draw_cm(ax, cms[m], classes, f"{NICE[m]}  ({split} split)")
        for ax in axes.ravel()[n:]:
            ax.axis("off")
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6, label="fraction of true genre")
        fig.savefig(os.path.join(a.out, f"confusion_models_{split}.png"), dpi=170, bbox_inches="tight")
        plt.close(fig)

        # --- per-genre F1
        for m in a.models:
            f1 = per_class_prf(cms[m])[2]
            for i, c in enumerate(classes):
                f1_rows.append(dict(split=split, model=NICE[m], genre=c, f1=f1[i]))
            f1_rows.append(dict(split=split, model=NICE[m], genre="MACRO AVG", f1=f1.mean()))

        # --- metal family: can the model tell the three genres apart?
        for m in a.models:
            cm = cms[m]
            block = cm[np.ix_(fam, fam)]
            fam_total = cm[fam].sum()
            fam_rows.append(dict(
                split=split, model=NICE[m],
                family_recall=block.sum() / fam_total,                       # true family track -> predicted as ANY family genre
                within_family_acc=np.trace(block) / max(block.sum(), 1),     # ...and then the right one of the three
                always_heavy_metal_baseline=cm[hm].sum() / fam_total,        # guessing heavy-metal for every family track
                **{f"recall_{classes[i]}": cm[i, i] / max(cm[i].sum(), 1) for i in fam}))

    f1df = pd.DataFrame(f1_rows)
    f1df.round(3).to_csv(os.path.join(a.out, "per_genre_f1_models.csv"), index=False)
    for split in ("random", "artist-grouped"):
        wide = (f1df[f1df.split == split].pivot(index="genre", columns="model", values="f1")
                .reindex(classes + ["MACRO AVG"])[[NICE[m] for m in a.models]])
        print(f"\n=== per-genre F1, {split} split ===")
        print(wide.round(2).to_string())

    fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
    w = 0.8 / len(a.models)
    for ax, split in zip(axes, ("random", "artist-grouped")):
        sub = f1df[(f1df.split == split) & (f1df.genre != "MACRO AVG")]
        for mi, m in enumerate(a.models):
            vals = sub[sub.model == NICE[m]].set_index("genre").reindex(classes)["f1"].values
            ax.bar(np.arange(k) + mi * w - 0.4 + w / 2, vals, w, label=NICE[m])
        ax.set_title(f"{split} split"); ax.set_ylabel("F1"); ax.grid(axis="y", alpha=.3)
    axes[0].legend(fontsize=8, ncol=len(a.models))
    axes[1].set_xticks(range(k)); axes[1].set_xticklabels(classes, rotation=45, ha="right")
    fig.suptitle("Per-genre F1 by model")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "per_genre_f1_models.png"), dpi=200); plt.close(fig)

    famdf = pd.DataFrame(fam_rows)
    famdf.round(3).to_csv(os.path.join(a.out, "metal_family.csv"), index=False)
    print("\n=== metal / heavy-metal / hard-rock: can the models tell them apart? ===")
    print("family_recall = share of true family tracks predicted as ANY of the three")
    print("within_family_acc = of those, share given the correct one of the three")
    print("baseline = accuracy of saying 'heavy-metal' for every family track\n")
    print(famdf[["split", "model", "family_recall", "within_family_acc", "always_heavy_metal_baseline"]]
          .round(2).to_string(index=False))
    print(f"\nSaved to {a.out}/")
