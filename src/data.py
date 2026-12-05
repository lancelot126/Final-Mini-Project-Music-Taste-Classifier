"""Data loading, cleaning, and splitting for the Spotify genre project.

Expected CSV: Kaggle "Spotify Tracks Dataset" (maharshipandya), with columns such as
track_id, artists, track_name, popularity, duration_ms, explicit, danceability, energy,
key, loudness, mode, speechiness, acousticness, instrumentalness, liveness, valence,
tempo, time_signature, track_genre.  (Verify column names against your download.)
"""
import numpy as np
import pandas as pd

FEATURES = ["danceability", "energy", "key", "loudness", "mode", "speechiness",
            "acousticness", "instrumentalness", "liveness", "valence", "tempo",
            "time_signature", "duration_ms", "explicit"]

# Mix of easy-to-separate and deliberately confusable genres (metal / heavy-metal / hard-rock,
# techno / house). Change freely, but document the reasoning in the report.
DEFAULT_GENRES = ["classical", "jazz", "blues", "country", "hip-hop", "reggae",
                  "techno", "house", "metal", "heavy-metal", "hard-rock", "pop"]


def load_and_clean(csv_path, genres=DEFAULT_GENRES, features=FEATURES):
    """Returns (df, log). `log` records every cleaning step's row counts for the report."""
    log = {}
    df = pd.read_csv(csv_path)
    log["raw_rows"] = len(df)

    df = df[df["track_genre"].isin(genres)].copy()
    log["rows_in_selected_genres"] = len(df)

    df = df.dropna(subset=list(features) + ["artists", "track_id"])
    log["rows_after_dropna"] = len(df)

    # Spotify reports 0 when its audio analysis fails (a real track can't have 0 BPM).
    df = df[(df["tempo"] > 0) & (df["time_signature"] > 0)]
    log["rows_after_dropping_failed_analysis"] = len(df)

    # The same track_id can be listed under several genres -> label is ambiguous. Drop those tracks.
    n_genres_per_track = df.groupby("track_id")["track_genre"].nunique()
    ambiguous = n_genres_per_track[n_genres_per_track > 1].index
    log["ambiguous_multi_genre_tracks"] = len(ambiguous)
    df = df[~df["track_id"].isin(ambiguous)]

    # Exact duplicate rows of the same track within one genre.
    df = df.drop_duplicates(subset="track_id")
    # Re-releases / alternate IDs of the same song by the same artist.
    df = df.drop_duplicates(subset=["track_name", "artists", "track_genre"])
    log["rows_after_dedup"] = len(df)

    df["explicit"] = df["explicit"].astype(int)
    df["primary_artist"] = df["artists"].str.split(";").str[0].str.strip()
    log["n_artists"] = int(df["primary_artist"].nunique())
    log["class_counts"] = {k: int(v) for k, v in df["track_genre"].value_counts().items()}
    return df.reset_index(drop=True), log


def random_split(y, fracs=(0.7, 0.15, 0.15), seed=0):
    """Stratified random split -> (train_idx, val_idx, test_idx). Same artist may leak across splits."""
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        a, b = int(fracs[0] * len(idx)), int((fracs[0] + fracs[1]) * len(idx))
        tr.append(idx[:a]); va.append(idx[a:b]); te.append(idx[b:])
    return tuple(np.sort(np.concatenate(s)) for s in (tr, va, te))


def group_split(groups, fracs=(0.7, 0.15, 0.15), seed=0):
    """Split so that no group (e.g. artist) appears in more than one split. Not stratified."""
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    counts = np.bincount(inv)
    targets = np.cumsum(fracs) * len(groups)
    split_of_group = np.zeros(len(uniq), dtype=int)
    cum = 0
    for g in rng.permutation(len(uniq)):
        split_of_group[g] = 0 if cum < targets[0] else (1 if cum < targets[1] else 2)
        cum += counts[g]
    s = split_of_group[inv]
    return tuple(np.where(s == k)[0] for k in range(3))


class Standardizer:
    """z-score scaling; fit on TRAIN only to avoid leakage."""
    def fit(self, X):
        self.mu, self.sd = X.mean(0), X.std(0)
        self.sd[self.sd == 0] = 1.0
        return self

    def transform(self, X):
        return (X - self.mu) / self.sd
