"""Surface-EMG gesture classification on SYNTHETIC data (pipeline demo, not human data)."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import butter, sosfiltfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score

FS = 1000
NAMES = ["rest", "fist", "open", "pinch"]
# mean activation of 4 electrodes for each gesture
PATTERNS = np.array([[.1,.1,.1,.1], [1,.8,.5,.4], [.4,.5,1,.8], [.8,.4,.4,.7]])
SOS = butter(4, [20, 450], "bandpass", fs=FS, output="sos")

def window(g, gain, rng, n=200):
    amp = PATTERNS[g]*gain*rng.lognormal(0, .25, 4)
    x = rng.standard_normal((n, 4))*amp + .08*rng.standard_normal((n, 4))
    x += .2*np.sin(2*np.pi*60*np.arange(n)/FS + rng.uniform(0, 6.28))[:, None]
    return sosfiltfilt(SOS, x, axis=0)

def features(x):
    d = np.diff(x, axis=0)
    mav = np.abs(x).mean(0)
    rms = np.sqrt((x**2).mean(0))
    wl = np.abs(d).sum(0)
    zc = (np.diff(np.signbit(x).astype(int), axis=0) != 0).sum(0)
    return np.concatenate([mav, rms, wl, zc])

def session(rng, n_per_class=150):
    gain = rng.lognormal(0, .2, 4)  # electrode placement differs per session
    y = np.repeat(np.arange(4), n_per_class)
    return np.array([features(window(g, gain, rng)) for g in y]), y

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    train = [session(rng) for _ in range(4)]
    X = np.vstack([s[0] for s in train]); y = np.hstack([s[1] for s in train])
    Xt, yt = session(rng)           # held-out session
    pred = LinearDiscriminantAnalysis().fit(X, y).predict(Xt)
    acc = accuracy_score(yt, pred)
    ConfusionMatrixDisplay.from_predictions(yt, pred, display_labels=NAMES, cmap="Blues", colorbar=False)
    plt.title(f"Held-out synthetic session: {acc:.1%}")
    out = Path(__file__).resolve().parents[2] / "assets" / "emg.png"
    plt.savefig(out, dpi=140, bbox_inches="tight")
    print(f"accuracy {acc:.4f}")
