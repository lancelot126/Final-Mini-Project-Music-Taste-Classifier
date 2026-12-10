"""Exploratory data analysis: figures and tables for the report.

Usage (from the project root):
    python3 eda.py --csv data/dataset.csv

Figures (saved in --out, default results/):
    eda_class_counts.png        genre sizes before vs. after cleaning
    eda_feature_histograms.png  distributions of six features (shows skew / outliers)
    eda_genre_heatmap.png       per-genre feature means, standardized across genres
    eda_correlation.png         feature-feature correlations
    eda_boxplots.png            spread of four key features per genre
    eda_genre_overlap.png       tracks listed under two selected genres (label ambiguity)
Tables (CSV):
    cleaning_log.csv, feature_summary.csv, genre_means.csv, genre_overlap.csv
"""
import argparse, itertools, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data import load_and_clean, FEATURES, DEFAULT_GENRES

ORDER = ["classical", "jazz", "blues", "country", "pop", "hip-hop", "reggae",
         "house", "techno", "hard-rock", "metal", "heavy-metal"]


def heatmap(ax, M, xlabels, ylabels, cmap, fmt="{:.1f}", vmin=None, vmax=None, annotate=True, thresh=None):
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(xlabels))); ax.set_xticklabels(xlabels, rotation=45, ha="right")
    ax.set_yticks(range(len(ylabels))); ax.set_yticklabels(ylabels)
    if annotate:
        lim = thresh if thresh is not None else (np.nanmax(np.abs(M)) * 0.6)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if abs(M[i, j]) > lim else "black")
    return im


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    P = lambda name: os.path.join(a.out, name)

    df, log = load_and_clean(a.csv)
    classes = [g for g in ORDER if g in set(df["track_genre"])]

    # ---- Table: cleaning log ------------------------------------------------------------
    steps = [("Raw dataset", log["raw_rows"]),
             ("Selected 12 genres", log["rows_in_selected_genres"]),
             ("After dropping missing values", log["rows_after_dropna"]),
             ("After dropping failed audio analysis", log["rows_after_dropping_failed_analysis"]),
             ("After removing multi-genre tracks and duplicates", log["rows_after_dedup"])]
    pd.DataFrame(steps, columns=["step", "rows"]).to_csv(P("cleaning_log.csv"), index=False)

    # ---- Figure 1: class counts before vs. after ---------------------------------------
    raw = pd.read_csv(a.csv)
    raw = raw[raw["track_genre"].isin(DEFAULT_GENRES)]
    before = raw.groupby("track_genre").size().reindex(classes)
    after = df["track_genre"].value_counts().reindex(classes)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(classes)); w = 0.4
    ax.bar(x - w / 2, before.values, w, label="before cleaning", color="#b7c9e2")
    ax.bar(x + w / 2, after.values, w, label="after cleaning", color="#2b5c9e")
    for i, v in enumerate(after.values):
        ax.text(i + w / 2, v + 10, str(int(v)), ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_ylabel("tracks"); ax.set_title("Genre sizes before vs. after cleaning"); ax.legend()
    fig.tight_layout(); fig.savefig(P("eda_class_counts.png"), dpi=200); plt.close(fig)

    # ---- Figure 2: feature histograms ---------------------------------------------------
    feats = ["instrumentalness", "speechiness", "acousticness", "loudness", "tempo", "duration_ms"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    for ax, f in zip(axes.ravel(), feats):
        v = df[f]
        if f == "duration_ms":
            v = v / 60000.0
            hi = np.percentile(v, 99)
            ax.hist(v[v <= hi], bins=40, color="#2b5c9e")
            ax.set_xlabel("minutes (clipped at 99th percentile)")
        else:
            ax.hist(v, bins=40, color="#2b5c9e")
            ax.set_xlabel(f)
        if f == "instrumentalness":
            ax.set_yscale("log")
        ax.set_title(f"{f}  (skew {df[f].skew():.1f})", fontsize=10)
        ax.set_ylabel("tracks" + (" (log scale)" if f == "instrumentalness" else ""))
    fig.suptitle("Feature distributions after cleaning")
    fig.tight_layout(); fig.savefig(P("eda_feature_histograms.png"), dpi=200); plt.close(fig)

    # ---- Table + Figure 3: per-genre feature means --------------------------------------
    gm = df.groupby("track_genre")[FEATURES].mean().reindex(classes)
    gm.round(3).to_csv(P("genre_means.csv"))
    z = (gm - gm.mean()) / gm.std().replace(0, 1)
    fig, ax = plt.subplots(figsize=(11, 6))
    im = heatmap(ax, z.values, FEATURES, classes, "RdBu_r", vmin=-2.5, vmax=2.5, thresh=1.5)
    fig.colorbar(im, ax=ax, label="genre mean, in std. devs. above/below the all-genre average")
    ax.set_title("What makes each genre distinctive? (per-genre feature means, standardized)")
    fig.tight_layout(); fig.savefig(P("eda_genre_heatmap.png"), dpi=200); plt.close(fig)

    # ---- Table: feature summary ---------------------------------------------------------
    summ = df[FEATURES].describe().T[["mean", "std", "min", "50%", "max"]]
    summ["skew"] = df[FEATURES].skew()
    summ.round(3).to_csv(P("feature_summary.csv"))

    # ---- Figure 4: correlation ----------------------------------------------------------
    C = df[FEATURES].corr().values
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = heatmap(ax, C, FEATURES, FEATURES, "RdBu_r", fmt="{:.2f}", vmin=-1, vmax=1, thresh=0.5)
    fig.colorbar(im, ax=ax, label="Pearson correlation")
    ax.set_title("Feature correlations (strongly correlated features carry overlapping information)")
    fig.tight_layout(); fig.savefig(P("eda_correlation.png"), dpi=200); plt.close(fig)

    # ---- Figure 5: boxplots -------------------------------------------------------------
    box_feats = ["energy", "acousticness", "instrumentalness", "speechiness"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    for ax, f in zip(axes.ravel(), box_feats):
        ax.boxplot([df.loc[df["track_genre"] == c, f].values for c in classes], showfliers=False)
        ax.set_xticklabels(classes, rotation=60, ha="right", fontsize=8)
        ax.set_title(f)
    fig.suptitle("Spread of key features within each genre (outliers hidden)")
    fig.tight_layout(); fig.savefig(P("eda_boxplots.png"), dpi=200); plt.close(fig)

    # ---- Table + Figure 6: genre overlap (label ambiguity) ------------------------------
    sel = raw[["track_id", "track_genre"]].drop_duplicates()
    idx = {c: i for i, c in enumerate(classes)}
    O = np.zeros((len(classes), len(classes)), dtype=int)
    for _, g in sel.groupby("track_id")["track_genre"]:
        gs = sorted(set(g))
        for g1, g2 in itertools.combinations(gs, 2):
            O[idx[g1], idx[g2]] += 1; O[idx[g2], idx[g1]] += 1
    pd.DataFrame(O, index=classes, columns=classes).to_csv(P("genre_overlap.csv"))
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = heatmap(ax, O.astype(float), classes, classes, "Oranges", fmt="{:.0f}",
                 vmin=0, vmax=max(1, O.max()), thresh=O.max() * 0.6)
    fig.colorbar(im, ax=ax, label="tracks listed under both genres")
    ax.set_title("Label ambiguity: tracks appearing under two of our 12 genres (removed in cleaning)")
    fig.tight_layout(); fig.savefig(P("eda_genre_overlap.png"), dpi=200); plt.close(fig)

    print("Saved to", a.out)
    for f in sorted(os.listdir(a.out)):
        if f.startswith("eda_") or f in ("cleaning_log.csv", "feature_summary.csv", "genre_means.csv", "genre_overlap.csv"):
            print("  ", f)
