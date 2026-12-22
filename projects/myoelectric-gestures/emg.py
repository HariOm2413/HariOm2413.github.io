"""Loading, windowing and feature extraction for the Lobachevsky University sEMG gesture dataset
(Myo armband, 8 channels, 36 subjects, 2 recording series each)."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

GESTURES = {1: "rest", 2: "fist", 3: "wrist flexion", 4: "wrist extension", 5: "radial deviation", 6: "ulnar deviation"}
N_CH = 8
FEATURES = ("log MAV", "log RMS", "log WL", "ZC rate", "SSC rate")
DEADBAND = 2e-5  # volts; ignores quantization-level jitter in ZC/SSC


def load_series(path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t").dropna()
    df = df.sort_values("time", kind="stable").reset_index(drop=True)
    df["class"] = df["class"].astype(int)
    return df


def features(seg: np.ndarray) -> np.ndarray:
    """seg: (samples, 8) -> 40 features: five time-domain features per channel."""
    d = np.diff(seg, axis=0)
    mav = np.abs(seg).mean(0)
    rms = np.sqrt((seg ** 2).mean(0))
    wl = np.abs(d).mean(0)                                   # mean absolute difference, robust to sample count
    zc = ((seg[:-1] * seg[1:] < 0) & (np.abs(d) > DEADBAND)).mean(0)
    ssc = ((d[:-1] * d[1:] < 0) & ((np.abs(d[:-1]) > DEADBAND) | (np.abs(d[1:]) > DEADBAND))).mean(0)
    eps = 1e-7
    return np.concatenate([np.log(mav + eps), np.log(rms + eps), np.log(wl + eps), zc, ssc])


def window_series(df: pd.DataFrame, win_ms: float, hop_ms: float | None = None,
                  trim_start_ms: float = 250, trim_end_ms: float = 100):
    """Windows that lie inside one gesture label. The first 250 ms after each onset and last 100 ms
    before each release are excluded to avoid transition artifacts. Returns (X, y)."""
    hop_ms = hop_ms or win_ms / 2
    t = df["time"].to_numpy(float)
    x = df[[f"channel{i}" for i in range(1, N_CH + 1)]].to_numpy(float)
    cls = df["class"].to_numpy()
    run = np.concatenate([[0], np.cumsum(cls[1:] != cls[:-1])])
    X, y = [], []
    for r in np.unique(run):
        idx = np.flatnonzero(run == r)
        g = cls[idx[0]]
        if g not in GESTURES:
            continue
        lo, hi = t[idx[0]] + trim_start_ms, t[idx[-1]] - trim_end_ms
        for s in np.arange(lo, hi - win_ms + 1e-9, hop_ms):
            a, b = np.searchsorted(t, [s, s + win_ms])
            if b - a >= 10:
                X.append(features(x[a:b]))
                y.append(g)
    return np.array(X), np.array(y)


def build_dataset(root, win_ms: float = 200):
    """Returns X (windows, 40), y (gesture 1-6), subject (int), series (1 or 2)."""
    root = Path(root)
    Xs, ys, subj, ser = [], [], [], []
    for d in sorted(p for p in root.iterdir() if p.is_dir() and p.name.isdigit()):
        for f in sorted(d.glob("*.txt")):
            X, y = window_series(load_series(f), win_ms)
            Xs.append(X); ys.append(y)
            subj += [int(d.name)] * len(y); ser += [int(f.name[0])] * len(y)
    return np.vstack(Xs), np.concatenate(ys), np.array(subj), np.array(ser)
