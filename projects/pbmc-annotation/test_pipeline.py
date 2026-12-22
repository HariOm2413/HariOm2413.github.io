import numpy as np
import pytest
import pipeline as p


@pytest.fixture(scope="module")
def processed():
    return p.preprocess(p.load())


def test_lineage_mapping():
    assert p.lineage("CD19+ B") == "B"
    assert p.lineage("CD8+ Cytotoxic T") == "T"
    assert p.lineage("CD4+/CD25 T Reg") == "T"
    assert p.lineage("CD34+") == "CD34+ progenitor"


def test_load_uses_raw_integer_counts():
    a = p.load()
    assert a.shape == (700, 765)
    assert np.allclose(a.X.data, np.round(a.X.data)) and a.X.min() >= 0
    assert set(a.obs["lineage"]) == {"B", "CD34+ progenitor", "Dendritic", "Monocyte", "NK", "T"}


def test_clusters_track_reference(processed):
    r = p.cluster_agreement(processed, "lineage")
    assert r["ARI"] > 0.3 and r["NMI"] > 0.5


def test_classifier_far_beats_baseline(processed):
    res = p.benchmark(processed, "lineage")
    assert res["logistic regression"]["macro_F1"] > 0.85
    assert res["logistic regression"]["accuracy"] > res["majority baseline"] + 0.4


def test_markers_are_canonical(processed):
    top, _ = p.marker_table(processed, n=5)
    assert {"NKG7", "GNLY"} & set(top["NK"])
    assert {"CD3D", "CD3E"} & set(top["T"])
    assert {"CD79A", "MS4A1"} & set(top["B"])
