import os
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import emg

DATA = Path(os.environ.get("EMG_DATA", "data/emg"))


def test_rms_of_sine_is_amplitude_over_root_two():
    t = np.arange(400) / 1000
    seg = np.tile((1e-3 * np.sin(2 * np.pi * 50 * t))[:, None], (1, 8))
    f = emg.features(seg)
    assert f.shape == (40,)
    assert np.allclose(np.exp(f[8:16]), 1e-3 / np.sqrt(2), rtol=.02)


def test_zero_crossing_rate_tracks_frequency():
    t = np.arange(1000) / 1000
    rate = lambda hz: emg.features(np.tile((1e-3 * np.sin(2 * np.pi * hz * t))[:, None], (1, 8)))[24]
    assert rate(100) > 1.8 * rate(50) > 0


def test_deadband_ignores_tiny_jitter():
    seg = np.tile((1e-6 * np.where(np.arange(200) % 2, 1, -1))[:, None], (1, 8))
    assert emg.features(seg)[24] == 0


def _fake_series():
    t = np.arange(0, 6000)
    cls = np.where(t < 3000, 2, 3)
    rng = np.random.default_rng(0)
    d = {"time": t, "class": cls, **{f"channel{i}": 1e-3 * rng.standard_normal(len(t)) for i in range(1, 9)}}
    return pd.DataFrame(d)


def test_windows_never_cross_a_label_change_or_include_onset():
    X, y = emg.window_series(_fake_series(), win_ms=200, hop_ms=100)
    assert set(y) == {2, 3}
    # first window of each gesture starts >= 250 ms after onset, last ends >= 100 ms before release
    n2 = (y == 2).sum()
    assert n2 == len(np.arange(250, 3000 - 100 - 200 + 1e-9, 100))


def test_unlabeled_and_unknown_classes_are_skipped():
    df = _fake_series(); df["class"] = 0
    X, y = emg.window_series(df, 200)
    assert len(y) == 0


@pytest.mark.skipif(not DATA.exists(), reason="dataset not downloaded (see README)")
def test_dataset_shape():
    X, y, subj, ser = emg.build_dataset(DATA, 200)
    assert len(np.unique(subj)) == 36 and set(ser) == {1, 2} and set(y) == set(emg.GESTURES)
    assert X.shape[1] == 40 and np.isfinite(X).all()
