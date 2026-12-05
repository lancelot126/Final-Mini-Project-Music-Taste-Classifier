"""First experiment: majority baseline vs. own softmax regression (vs. sklearn reference),
under a naive random split and an artist-grouped split.

Usage: python run_baselines.py --csv data/dataset.csv
"""
import argparse, json, time
import numpy as np
from src.data import (load_and_clean, FEATURES, DEFAULT_GENRES, random_split, group_split, Standardizer)
from src.metrics import accuracy, macro_f1
from src.softmax_regression import SoftmaxRegression


def run(df, split_name, seed, classes):
    y = df["track_genre"].map({c: i for i, c in enumerate(classes)}).values
    X = df[FEATURES].values.astype(float)
    if split_name == "random":
        tr, va, te = random_split(y, seed=seed)
    else:
        tr, va, te = group_split(df["primary_artist"].values, seed=seed)
    sc = Standardizer().fit(X[tr])
    Xtr, Xva, Xte = sc.transform(X[tr]), sc.transform(X[va]), sc.transform(X[te])
    k, out = len(classes), {}

    maj = np.bincount(y[tr], minlength=k).argmax()
    p = np.full(len(te), maj)
    out["majority"] = (accuracy(y[te], p), macro_f1(y[te], p, k), 0.0)

    t = time.time()
    m = SoftmaxRegression(lr=0.1, epochs=100, batch_size=256, l2=1e-3, seed=seed)
    m.fit(Xtr, y[tr], Xva, y[va], n_classes=k)
    p = m.predict(Xte)
    out["softmax (ours)"] = (accuracy(y[te], p), macro_f1(y[te], p, k), time.time() - t)

    try:  # reference implementation to sanity-check ours
        from sklearn.linear_model import LogisticRegression
        t = time.time()
        ref = LogisticRegression(C=1e3, max_iter=500).fit(Xtr, y[tr])
        p = ref.predict(Xte)
        out["softmax (sklearn ref)"] = (accuracy(y[te], p), macro_f1(y[te], p, k), time.time() - t)
    except ImportError:
        pass
    return out, (len(tr), len(va), len(te))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()

    df, log = load_and_clean(a.csv)
    print(json.dumps(log, indent=2))
    classes = [g for g in DEFAULT_GENRES if g in set(df["track_genre"])]

    results = {}
    for split in ("random", "artist-grouped"):
        for seed in range(a.seeds):
            res, sizes = run(df, split, seed, classes)
            for name, v in res.items():
                results.setdefault((split, name), []).append(v)
    print(f"\n{'split':16s}{'model':24s}{'accuracy':>14s}{'macro-F1':>14s}{'time(s)':>10s}")
    for (split, name), v in results.items():
        v = np.array(v)
        print(f"{split:16s}{name:24s}{v[:,0].mean():8.3f}±{v[:,0].std():.3f}"
              f"{v[:,1].mean():8.3f}±{v[:,1].std():.3f}{v[:,2].mean():10.2f}")
