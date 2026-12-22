"""Experiments for prosthesis-style gesture control: python evaluate.py DATA_DIR [OUT_DIR]

Question: how well can a classifier control a hand for a NEW wearer, and what helps?
 A. within-subject: train on a person's series 1, test on their series 2
 B. cross-subject (leave one subject out): train only on the other 35 people
    B2 adds label-free per-subject feature standardization (uses unlabeled series 1 of the new wearer)
 C. B2 plus a few labelled windows per gesture from the new wearer (calibration)
 D. accuracy against window length (longer windows add control delay)
"""
from __future__ import annotations
import sys, warnings
from pathlib import Path
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from emg import GESTURES, build_dataset

warnings.filterwarnings("ignore")
SEED, TARGET_WEIGHT = 0, 10  # weight (row replication) for the new wearer's calibration windows; not tuned


def lda():
    return LDA(solver="lsqr", shrinkage="auto")


def standardize_per_subject(X, subj, ser):
    """Z-score each subject's features using only their own unlabeled series-1 windows."""
    out = X.copy()
    for s in np.unique(subj):
        ref = X[(subj == s) & (ser == 1)]
        out[subj == s] = (X[subj == s] - ref.mean(0)) / (ref.std(0) + 1e-9)
    return out


def within_subject(X, y, subj, ser):
    acc = []
    for s in np.unique(subj):
        tr, te = (subj == s) & (ser == 1), (subj == s) & (ser == 2)
        m = make_pipeline(StandardScaler(), lda()).fit(X[tr], y[tr])
        acc.append(np.mean(m.predict(X[te]) == y[te]))
    return np.array(acc)


def loso(X, y, subj, ser, make_model, k=0, draws=3, return_preds=False, target_only=False):
    """Leave-one-subject-out. Test on the held-out person's series 2. If k>0, k labelled windows per
    gesture from their series 1 are used for calibration (averaged over random draws)."""
    rng = np.random.default_rng(SEED)
    acc, preds = [], []
    for s in np.unique(subj):
        te = (subj == s) & (ser == 2)
        base = subj != s
        accs = []
        for _ in range(draws if k else 1):
            Xtr, ytr = X[base], y[base]
            if k:
                cal = np.concatenate([rng.choice(np.flatnonzero((subj == s) & (ser == 1) & (y == g)), k, replace=False)
                                      for g in GESTURES])
                if target_only:
                    Xtr, ytr = X[cal], y[cal]
                else:
                    Xtr = np.vstack([Xtr] + [X[cal]] * TARGET_WEIGHT)
                    ytr = np.concatenate([ytr] + [y[cal]] * TARGET_WEIGHT)
            m = make_model().fit(Xtr, ytr)
            p = m.predict(X[te])
            accs.append(np.mean(p == y[te]))
            if return_preds and not k:
                preds.append((y[te], p))
        acc.append(np.mean(accs))
    return (np.array(acc), preds) if return_preds else np.array(acc)


def ci(a):
    return 1.96 * a.std(ddof=1) / np.sqrt(len(a))


def report(name, a):
    print(f"{name:52s} {100 * a.mean():5.1f}% +/- {100 * a.std():4.1f}  (median {100 * np.median(a):.1f}%, worst {100 * a.min():.1f}%)")


def main(data, out="../../assets"):
    out = Path(out)
    X, y, subj, ser = build_dataset(data, 200)
    print(f"{len(y)} windows of 200 ms, {len(np.unique(subj))} subjects, {len(GESTURES)} gestures (chance {100 / len(GESTURES):.1f}%)")
    R = {}
    R["A"] = within_subject(X, y, subj, ser); report("A. within-subject (train series 1, test series 2)", R["A"])
    scaled = lambda: make_pipeline(StandardScaler(), lda())
    R["B"] = loso(X, y, subj, ser, scaled); report("B. new wearer, no calibration (LDA)", R["B"])
    Xs = standardize_per_subject(X, subj, ser)
    R["B2"], preds = loso(Xs, y, subj, ser, lda, return_preds=True); report("B2. + label-free per-subject standardization", R["B2"])
    for name, mk in (("logistic regression", lambda: LogisticRegression(max_iter=1000)),
                     ("random forest", lambda: RandomForestClassifier(200, n_jobs=2, random_state=SEED))):
        report(f"   B2 with {name}", loso(Xs, y, subj, ser, mk))
    ks = [0, 1, 3, 10]
    cal = {k: R["B2"] if k == 0 else loso(Xs, y, subj, ser, lda, k=k) for k in ks}
    only = {k: loso(Xs, y, subj, ser, lda, k=k, target_only=True) for k in ks[1:] if k >= 3}
    for k in ks[1:]:
        report(f"C. + {k:2d} labelled windows/gesture (pooled + wearer)", cal[k])
        if k in only:
            report(f"   {k:2d} labelled windows/gesture, wearer only", only[k])
    wins = [50, 100, 150, 200, 300, 400]
    wacc = {}
    for w in wins:
        Xw, yw, sw, rw = build_dataset(data, w)
        wacc[w] = loso(standardize_per_subject(Xw, sw, rw), yw, sw, rw, lda)
        report(f"D. window {w:3d} ms (B2)", wacc[w])
    import json
    summ = lambda a: {"mean": round(float(100 * a.mean()), 1), "sd": round(float(100 * a.std()), 1), "median": round(float(100 * np.median(a)), 1), "worst": round(float(100 * a.min()), 1)}
    Path("results.json").write_text(json.dumps({"A_within_subject": summ(R["A"]), "B_new_wearer_raw": summ(R["B"]), "B2_new_wearer_standardized": summ(R["B2"]),
        "C_pooled_plus_wearer": {k: summ(v) for k, v in cal.items()}, "C_wearer_only": {k: summ(v) for k, v in only.items()},
        "D_window_ms": {k: summ(v) for k, v in wacc.items()}}, indent=1))
    figures(data, out, R, cal, only, wacc, preds)


def figures(data, out, R, cal, only, wacc, preds):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    from emg import load_series
    # 1. raw signals
    df = load_series(sorted(Path(data, "01").glob("1_*.txt"))[0])
    t = (df["time"].to_numpy() - df["time"].iloc[0]) / 1000
    env = df[[f"channel{i}" for i in (1, 3, 5, 7)]].abs().rolling(100, center=True).mean().to_numpy() * 1e3
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for i in range(4):
        ax.plot(t, env[:, i] + 1.6 * i, lw=.7)
    cls = df["class"].to_numpy(); run = np.concatenate([[0], np.cumsum(cls[1:] != cls[:-1])])
    cols = plt.cm.Set2(np.arange(6))
    for r in np.unique(run):
        idx = np.flatnonzero(run == r)
        if cls[idx[0]] in GESTURES:
            ax.axvspan(t[idx[0]], t[idx[-1]], color=cols[cls[idx[0]] - 1], alpha=.35, lw=0)
            ax.text((t[idx[0]] + t[idx[-1]]) / 2, 6.55, GESTURES[cls[idx[0]]].replace(" ", "\n"), ha="center", va="top", fontsize=5.5)
    ax.set(xlabel="Seconds", yticks=[], ylim=(-.3, 6.6), title="Subject 01, 4 of 8 channels (rectified, smoothed); shading = gesture")
    fig.savefig(out / "myo_signal.png", dpi=140, bbox_inches="tight"); plt.close(fig)
    # 2. per-subject accuracy
    fig, ax = plt.subplots(figsize=(6, 3.8))
    series = [("within-subject\n(own training data)", R["A"]), ("new wearer,\nraw", R["B"]), ("new wearer,\nstandardized", R["B2"]), ("new wearer,\n+3 labelled/gesture", cal[3])]
    ax.boxplot([100 * a for _, a in series], tick_labels=[n for n, _ in series], showmeans=True)
    ax.axhline(100 / 6, ls=":", c="gray"); ax.text(4.45, 100 / 6 + 1, "chance", ha="right", fontsize=7, color="gray")
    ax.set(ylabel="Accuracy per subject (%)", title="36 subjects, 6 gestures, 200 ms windows"); ax.tick_params(axis="x", labelsize=7)
    fig.savefig(out / "myo_subjects.png", dpi=140, bbox_inches="tight"); plt.close(fig)
    # 3. calibration curve + window length
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ks = sorted(cal)
    ax[0].errorbar(ks, [100 * cal[k].mean() for k in ks], [100 * ci(cal[k]) for k in ks], marker="o", capsize=3, label="pooled + wearer windows")
    ko = sorted(only)
    ax[0].errorbar(ko, [100 * only[k].mean() for k in ko], [100 * ci(only[k]) for k in ko], marker="s", capsize=3, label="wearer windows only")
    ax[0].set(xlabel="Labelled windows per gesture from new wearer", ylabel="Accuracy (%)", title="Labelled data from the new wearer\n(mean and 95% CI over 36 subjects)"); ax[0].legend(fontsize=8)
    ws = sorted(wacc)
    ax[1].errorbar(ws, [100 * wacc[w].mean() for w in ws], [100 * ci(wacc[w]) for w in ws], marker="o", capsize=3)
    ax[1].set(xlabel="Window length (ms)", ylabel="Accuracy (%)", title="Window length: accuracy vs delay\n(mean and 95% CI over 36 subjects)")
    fig.savefig(out / "myo_curves.png", dpi=140, bbox_inches="tight"); plt.close(fig)
    # 4. confusion
    yt = np.concatenate([p[0] for p in preds]); yp = np.concatenate([p[1] for p in preds])
    fig, ax = plt.subplots(figsize=(5.6, 5))
    ConfusionMatrixDisplay.from_predictions(yt, yp, display_labels=list(GESTURES.values()), ax=ax, cmap="Blues", colorbar=False,
                                            normalize="true", values_format=".2f", xticks_rotation=40)
    ax.set_title("New wearer, standardized (row-normalized)"); fig.savefig(out / "myo_confusion.png", dpi=140, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]) if len(sys.argv) > 2 else Path("../../assets"))
