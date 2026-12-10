"""Experiments on our softmax regression: learning rate, regularization, batch size, features, preprocessing.

Experiments (choose with --exps; default = all):
  lr          learning-rate sweep: training / validation loss curves
  l2          L2-strength sweep + a validation-tuned softmax (grid over lr x l2, chosen on validation only)
  batch       full-batch vs mini-batch vs pure SGD: loss vs. epochs and vs. wall-clock time
  features    leave-one-feature-out ablation
  preprocess  scaling / log-transform / clipping / dropping features / one-hot key, for softmax AND the tree

Usage (from the project root):
    python3 run_softmax_experiments.py --csv data/dataset.csv --seeds 5
    python3 run_softmax_experiments.py --csv data/dataset.csv --seeds 5 --exps lr l2

Outputs (in --out, default results/): softmax_lr_curves.png, softmax_l2_sweep.png, softmax_batch_size.png,
softmax_feature_ablation.png and softmax_*.csv tables.
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data import load_and_clean, FEATURES, DEFAULT_GENRES, Standardizer
from src.metrics import accuracy, macro_f1
from src.softmax_regression import SoftmaxRegression
from src.decision_tree import DecisionTree
from src.models_zoo import make_split

SPLITS = ("random", "artist-grouped")
HP = dict(lr=0.1, epochs=100, batch_size=256, l2=1e-3)          # default softmax settings used everywhere
SKEWED = ["instrumentalness", "speechiness", "acousticness"]
DROP4 = ["key", "time_signature", "mode", "explicit"]           # the four features the tree barely used
VARIANTS = ["base", "no_scaling", "drop4", "log", "log_drop4", "clip_duration", "key_onehot"]


def scores(y, p, k):
    return accuracy(y, p), macro_f1(y, p, k)


def agg(rows, keys):
    d = pd.DataFrame(rows)
    g = d.groupby(keys, sort=False)
    mean = g.mean(numeric_only=True).drop(columns=["seed"], errors="ignore")
    std = g.std(numeric_only=True, ddof=0).drop(columns=["seed"], errors="ignore").add_suffix("_std")
    return pd.concat([mean, std], axis=1)


def standardized(M, tr):
    return Standardizer().fit(M[tr]).transform(M)               # statistics from TRAIN rows only


def build_variant(variant, df, tr):
    """Raw (unscaled) feature matrix for a preprocessing variant. Parameters come from train rows only."""
    D = df[FEATURES].astype(float).copy()
    cols = list(FEATURES)
    if variant in ("drop4", "log_drop4"):
        cols = [c for c in cols if c not in DROP4]
    if variant in ("log", "log_drop4"):
        for c in SKEWED:
            D[c] = np.log(np.clip(D[c], 0, None) + 1e-3)
        D["duration_ms"] = np.log(np.clip(D["duration_ms"], 1, None))
    if variant == "clip_duration":
        D["duration_ms"] = D["duration_ms"].clip(upper=np.percentile(D["duration_ms"].values[tr], 99))
    if variant == "key_onehot":
        cols = [c for c in cols if c != "key"]
        return np.hstack([D[cols].values, np.eye(12)[D["key"].astype(int).values]])
    return D[cols].values


def lab(b):
    return "full batch" if b is None else str(b)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--exps", nargs="+", default=["lr", "l2", "batch", "features", "preprocess"],
                    choices=["lr", "l2", "batch", "features", "preprocess"])
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    P = lambda f: os.path.join(a.out, f)
    np.seterr(all="ignore")                                     # the no-scaling variant is expected to blow up

    df, _ = load_and_clean(a.csv)
    classes = [g for g in DEFAULT_GENRES if g in set(df["track_genre"])]
    k = len(classes)
    y = df["track_genre"].map({c: i for i, c in enumerate(classes)}).values
    Xraw = df[FEATURES].values.astype(float)
    splits = {(s, seed): make_split(df, y, s, seed) for s in SPLITS for seed in range(a.seeds)}

    def fit_eval(Xs, tr, va, te, seed, **hp):
        h = {**HP, **hp}
        m = SoftmaxRegression(seed=seed, **h).fit(Xs[tr], y[tr], Xs[va], y[va], n_classes=k)
        return m, scores(y[va], m.predict(Xs[va]), k), scores(y[te], m.predict(Xs[te]), k)

    # ------------------------------------------------------------------ learning rate
    if "lr" in a.exps:
        print("\n##### learning rate #####", flush=True)
        LRS, H, rows = [0.001, 0.01, 0.1, 0.5, 1.0], {}, []
        for (split, seed), (tr, va, te) in splits.items():
            Xs = standardized(Xraw, tr)
            for lr in LRS:
                m, v, t = fit_eval(Xs, tr, va, te, seed, lr=lr)
                H.setdefault((split, lr), []).append(m.history)
                rows.append(dict(split=split, lr=lr, seed=seed, train_loss=m.history["train_loss"][-1],
                                 val_loss=m.history["val_loss"][-1], val_f1=v[1], test_acc=t[0], test_f1=t[1]))
        tab = agg(rows, ["split", "lr"]); tab.round(4).to_csv(P("softmax_lr.csv"))
        print(f"{'split':16s}{'lr':>7s}{'train loss':>12s}{'val loss':>10s}{'test acc':>16s}{'test macro-F1':>18s}")
        for (split, lr), r in tab.iterrows():
            print(f"{split:16s}{lr:7.3f}{r.train_loss:12.3f}{r.val_loss:10.3f}"
                  f"{r.test_acc:9.3f}±{r.test_acc_std:.3f}{r.test_f1:11.3f}±{r.test_f1_std:.3f}")
        fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
        for c, split in enumerate(SPLITS):
            for lr in LRS:
                for r_i, key in enumerate(("train_loss", "val_loss")):
                    axes[r_i, c].plot(np.mean([h[key] for h in H[(split, lr)]], axis=0), label=f"lr = {lr}")
            axes[0, c].set_title(f"{split} split: training loss"); axes[1, c].set_title(f"{split} split: validation loss")
            axes[1, c].set_xlabel("epoch")
            for r_i in (0, 1):
                axes[r_i, c].set_ylabel("cross-entropy + L2"); axes[r_i, c].grid(alpha=.3)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle("Softmax regression: learning-rate sweep (mean over seeds, batch 256, L2 = 1e-3)")
        fig.tight_layout(); fig.savefig(P("softmax_lr_curves.png"), dpi=200); plt.close(fig)

    # ------------------------------------------------------------------ L2 + tuned
    if "l2" in a.exps:
        print("\n##### L2 regularization #####", flush=True)
        L2S, rows = [0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0], []
        tuned_rows, choices = [], {s: {} for s in SPLITS}
        for (split, seed), (tr, va, te) in splits.items():
            Xs = standardized(Xraw, tr)
            for l2 in L2S:
                m, v, t = fit_eval(Xs, tr, va, te, seed, l2=l2)
                rows.append(dict(split=split, l2=l2, seed=seed, val_acc=v[0], val_f1=v[1], test_acc=t[0], test_f1=t[1]))
            best = None
            for lr in (0.03, 0.1, 0.3):
                for l2 in (1e-4, 1e-3, 1e-2):
                    m, v, t = fit_eval(Xs, tr, va, te, seed, lr=lr, l2=l2)
                    if best is None or v[1] > best[0]:
                        best = (v[1], lr, l2, t)
            choices[split][(best[1], best[2])] = choices[split].get((best[1], best[2]), 0) + 1
            tuned_rows.append(dict(split=split, seed=seed, test_acc=best[3][0], test_f1=best[3][1]))
        tab = agg(rows, ["split", "l2"]); tab.round(4).to_csv(P("softmax_l2.csv"))
        print(f"{'split':16s}{'L2':>9s}{'val F1':>9s}{'test acc':>16s}{'test macro-F1':>18s}")
        for (split, l2), r in tab.iterrows():
            print(f"{split:16s}{l2:9.0e}{r.val_f1:9.3f}{r.test_acc:9.3f}±{r.test_acc_std:.3f}{r.test_f1:11.3f}±{r.test_f1_std:.3f}")
        tt = agg(tuned_rows, ["split"]); tt.round(4).to_csv(P("softmax_tuned.csv"))
        print("\nvalidation-tuned softmax (grid: lr in {0.03, 0.1, 0.3} x L2 in {1e-4, 1e-3, 1e-2}, chosen on validation macro-F1):")
        for split, r in tt.iterrows():
            top = sorted(choices[split].items(), key=lambda kv: -kv[1])[:3]
            print(f"  {split:16s} test acc {r.test_acc:.3f}±{r.test_acc_std:.3f}  macro-F1 {r.test_f1:.3f}±{r.test_f1_std:.3f}"
                  f"   chosen (lr, L2) x count: {top}")
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
        xs = [1e-6 if l == 0 else l for l in L2S]
        for ax, split in zip(axes, SPLITS):
            sub = tab.loc[split]
            ax.errorbar(xs, sub.test_f1, yerr=sub.test_f1_std, fmt="o-", capsize=3, label="test macro-F1", color="#2b5c9e")
            ax.plot(xs, sub.val_f1, "s--", label="validation macro-F1", color="#b25c2b")
            ax.set_xscale("log"); ax.set_xticks(xs); ax.set_xticklabels(["0"] + [f"{l:g}" for l in L2S[1:]], fontsize=8)
            ax.set_xlabel("L2 strength"); ax.set_title(f"{split} split"); ax.grid(alpha=.3)
        axes[0].set_ylabel("macro-F1"); axes[0].legend()
        fig.suptitle("Softmax regression: effect of L2 regularization")
        fig.tight_layout(); fig.savefig(P("softmax_l2_sweep.png"), dpi=200); plt.close(fig)

    # ------------------------------------------------------------------ batch size
    if "batch" in a.exps:
        print("\n##### batch size (30 epochs, lr 0.1) #####", flush=True)
        BS, EP, H, rows = [None, 1024, 256, 64, 16, 1], 30, {}, []
        for (split, seed), (tr, va, te) in splits.items():
            Xs = standardized(Xraw, tr)
            for b in BS:
                m, v, t = fit_eval(Xs, tr, va, te, seed, batch_size=b, epochs=EP)
                H.setdefault((split, b), []).append(m.history)
                n_upd = EP * int(np.ceil(len(tr) / (len(tr) if b is None else b)))
                rows.append(dict(split=split, batch=lab(b), seed=seed, updates=n_upd, train_seconds=m.history["time"][-1],
                                 val_loss=m.history["val_loss"][-1], test_acc=t[0], test_f1=t[1]))
        tab = agg(rows, ["split", "batch"]); tab.round(4).to_csv(P("softmax_batchsize.csv"))
        print(f"{'split':16s}{'batch':>11s}{'updates':>10s}{'train(s)':>10s}{'val loss':>10s}{'test acc':>16s}{'test macro-F1':>18s}")
        for (split, b), r in tab.iterrows():
            print(f"{split:16s}{b:>11s}{r.updates:10.0f}{r.train_seconds:10.2f}{r.val_loss:10.3f}"
                  f"{r.test_acc:9.3f}±{r.test_acc_std:.3f}{r.test_f1:11.3f}±{r.test_f1_std:.3f}")
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for b in BS:
            hs = H[("random", b)]
            loss = np.mean([h["val_loss"] for h in hs], axis=0)
            t = np.mean([h["time"] for h in hs], axis=0)
            axes[0].plot(range(1, EP + 1), loss, label=lab(b))
            axes[1].plot(t, loss, label=lab(b))
        axes[0].set_xlabel("epoch"); axes[1].set_xlabel("training time (seconds, log scale)"); axes[1].set_xscale("log")
        for ax in axes:
            ax.set_ylabel("validation loss"); ax.grid(alpha=.3)
        axes[0].legend(title="batch size", fontsize=8)
        fig.suptitle("Softmax regression: batch size, random split (lr fixed at 0.1)")
        fig.tight_layout(); fig.savefig(P("softmax_batch_size.png"), dpi=200); plt.close(fig)

    # ------------------------------------------------------------------ leave-one-feature-out
    if "features" in a.exps:
        print("\n##### leave-one-feature-out #####", flush=True)
        rows = []
        for (split, seed), (tr, va, te) in splits.items():
            _, _, base = fit_eval(standardized(Xraw, tr), tr, va, te, seed)
            for j, f in enumerate(FEATURES):
                keep = [i for i in range(len(FEATURES)) if i != j]
                _, _, t = fit_eval(standardized(Xraw[:, keep], tr), tr, va, te, seed)
                rows.append(dict(split=split, feature=f, seed=seed, f1_drop=base[1] - t[1], acc_drop=base[0] - t[0]))
        tab = agg(rows, ["split", "feature"]); tab.round(4).to_csv(P("softmax_feature_ablation.csv"))
        order = tab.loc["random"].sort_values("f1_drop", ascending=False).index.tolist()
        print("macro-F1 LOST when a feature is removed (positive = the feature helps; mean ± std over seeds)")
        print(f"{'feature':18s}{'random':>16s}{'artist-grouped':>18s}")
        for f in order:
            r1, r2 = tab.loc[("random", f)], tab.loc[("artist-grouped", f)]
            print(f"{f:18s}{r1.f1_drop:9.3f}±{r1.f1_drop_std:.3f}{r2.f1_drop:11.3f}±{r2.f1_drop_std:.3f}")
        fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
        for ax, split in zip(axes, SPLITS):
            sub = tab.loc[split].loc[order]
            ax.barh(range(len(order)), sub.f1_drop, xerr=sub.f1_drop_std, color="#2b5c9e", capsize=2)
            ax.set_yticks(range(len(order))); ax.set_yticklabels(order); ax.invert_yaxis()
            ax.axvline(0, color="k", lw=.8); ax.set_title(f"{split} split"); ax.grid(axis="x", alpha=.3)
            ax.set_xlabel("macro-F1 lost when the feature is removed")
        fig.suptitle("Softmax regression: leave-one-feature-out ablation")
        fig.tight_layout(); fig.savefig(P("softmax_feature_ablation.png"), dpi=200); plt.close(fig)

    # ------------------------------------------------------------------ preprocessing variants
    if "preprocess" in a.exps:
        print("\n##### preprocessing variants (softmax vs. tree) #####", flush=True)
        rows = []
        for (split, seed), (tr, va, te) in splits.items():
            for v in VARIANTS:
                M = build_variant(v, df, tr)
                Ms = M if v == "no_scaling" else standardized(M, tr)
                _, _, ts = fit_eval(Ms, tr, va, te, seed)
                tree = DecisionTree(max_depth=8, seed=seed).fit(M[tr], y[tr], n_classes=k)
                tt = scores(y[te], tree.predict(M[te]), k)
                rows.append(dict(split=split, variant=v, seed=seed, softmax_acc=ts[0], softmax_f1=ts[1],
                                 tree_acc=tt[0], tree_f1=tt[1]))
        tab = agg(rows, ["split", "variant"]); tab.round(4).to_csv(P("softmax_preprocessing.csv"))
        print(f"{'split':16s}{'variant':16s}{'softmax acc':>14s}{'softmax F1':>14s}{'tree acc':>13s}{'tree F1':>13s}")
        for (split, v), r in tab.iterrows():
            print(f"{split:16s}{v:16s}{r.softmax_acc:8.3f}±{r.softmax_acc_std:.3f}{r.softmax_f1:8.3f}±{r.softmax_f1_std:.3f}"
                  f"{r.tree_acc:7.3f}±{r.tree_acc_std:.3f}{r.tree_f1:7.3f}±{r.tree_f1_std:.3f}")
    print(f"\nSaved to {a.out}/")
