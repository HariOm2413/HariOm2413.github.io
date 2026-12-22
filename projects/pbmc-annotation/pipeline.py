"""Single-cell immune cell annotation on real 10x Genomics PBMC data.

Data: the 700-cell, 765-gene subset of the 68k PBMC dataset that ships with Scanpy
(raw integer counts and reference cell-type labels). Run: python pipeline.py [outdir]
"""
from __future__ import annotations
import sys, warnings
from pathlib import Path
import anndata as ad
import numpy as np
import scanpy as sc
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score, f1_score, normalized_mutual_info_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")
SEED = 0
LINEAGE = {"Dendritic": "Dendritic", "CD14+ Monocyte": "Monocyte", "CD19+ B": "B",
           "CD56+ NK": "NK", "CD34+": "CD34+ progenitor"}  # every other label is a T-cell subset
MARKERS = {"T": ["CD3E", "CD3D", "IL7R"], "B": ["MS4A1", "CD79A"], "NK": ["NKG7", "GNLY"],
           "Monocyte / myeloid": ["LYZ", "S100A8", "CST3", "FCGR3A"], "Antigen presentation": ["HLA-DRA"]}


def lineage(label: str) -> str:
    return LINEAGE.get(label, "T")


def load() -> ad.AnnData:
    ref = sc.datasets.pbmc68k_reduced()
    counts = ref.layers["counts"]
    counts = counts.toarray() if sparse.issparse(counts) else np.asarray(counts)
    a = ad.AnnData(sparse.csr_matrix(counts.astype(np.float32)), obs=ref.obs[["bulk_labels"]].copy(), var=ref.var[[]].copy())
    a.obs["label"] = a.obs["bulk_labels"].astype(str)
    a.obs["lineage"] = a.obs["label"].map(lineage)
    return a


def preprocess(a: ad.AnnData) -> ad.AnnData:
    """Library-size normalize, log transform, PCA, kNN graph, Leiden clusters, UMAP.
    The 765 genes are already highly variable genes chosen by the dataset authors."""
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    a.layers["lognorm"] = a.X.copy()
    sc.pp.scale(a, max_value=10)
    sc.tl.pca(a, n_comps=30, random_state=SEED)
    sc.pp.neighbors(a, n_neighbors=15, n_pcs=20, random_state=SEED)
    sc.tl.leiden(a, resolution=1.0, flavor="igraph", n_iterations=2, directed=False, random_state=SEED)
    sc.tl.umap(a, random_state=SEED)
    return a


def cluster_agreement(a: ad.AnnData, key="label") -> dict:
    return {"ARI": adjusted_rand_score(a.obs[key], a.obs["leiden"]),
            "NMI": normalized_mutual_info_score(a.obs[key], a.obs["leiden"]),
            "n_clusters": int(a.obs["leiden"].nunique())}


def benchmark(a: ad.AnnData, target="label", folds=5) -> dict:
    """Stratified cross-validation of three classifiers on log-normalized expression.
    Scaling happens inside each training fold. Models use default hyperparameters (no tuning)."""
    X = a.layers["lognorm"]
    X = X.toarray() if sparse.issparse(X) else np.asarray(X)
    y = a.obs[target].to_numpy()
    cv = StratifiedKFold(folds, shuffle=True, random_state=SEED)
    models = {"logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
              "linear SVM": make_pipeline(StandardScaler(), LinearSVC(class_weight="balanced")),
              "random forest": RandomForestClassifier(300, class_weight="balanced", random_state=SEED, n_jobs=2)}
    out = {"majority baseline": float(np.mean(y == max(set(y), key=list(y).count)))}
    preds = {}
    for name, m in models.items():
        p = cross_val_predict(m, X, y, cv=cv)
        preds[name] = p
        out[name] = {"accuracy": float(np.mean(p == y)), "balanced_accuracy": float(balanced_accuracy_score(y, p)),
                     "macro_F1": float(f1_score(y, p, average="macro"))}
    out["_preds"] = preds
    return out


def marker_table(a: ad.AnnData, n=5) -> dict:
    b = a.copy(); b.X = b.layers["lognorm"]
    sc.tl.rank_genes_groups(b, "lineage", method="wilcoxon")
    return {g: list(b.uns["rank_genes_groups"]["names"][g][:n]) for g in b.obs["lineage"].unique()}, b


def figures(a, bench, markers_adata, out: Path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    sc.pl.umap(a, color="lineage", ax=ax[0], show=False, title="Reference lineage", legend_loc="on data", legend_fontsize=7)
    sc.pl.umap(a, color="leiden", ax=ax[1], show=False, title="Unsupervised Leiden clusters", legend_loc="on data", legend_fontsize=8)
    fig.savefig(out / "pbmc_umap.png", dpi=140, bbox_inches="tight"); plt.close(fig)
    y = a.obs["lineage"].to_numpy(); names = sorted(set(y))
    fig, ax = plt.subplots(figsize=(5.8, 5))
    ConfusionMatrixDisplay.from_predictions(y, bench["_preds"]["logistic regression"], labels=names, ax=ax,
                                            cmap="Blues", colorbar=False, xticks_rotation=40)
    ax.set_title("Lineage prediction, 5-fold cross-validation"); fig.savefig(out / "pbmc_confusion.png", dpi=140, bbox_inches="tight"); plt.close(fig)
    markers_adata.var_names_make_unique()
    sc.pl.dotplot(markers_adata, MARKERS, groupby="lineage", show=False, standard_scale="var", use_raw=False)
    plt.gcf().savefig(out / "pbmc_markers.png", dpi=140, bbox_inches="tight"); plt.close("all")


def main(out="../../assets"):
    out = Path(out)
    a = preprocess(load())
    print(f"{a.n_obs} cells, {a.n_vars} genes, {a.obs['label'].nunique()} labels")
    for key in ("label", "lineage"):
        r = cluster_agreement(a, key)
        print(f"Leiden vs {key}: ARI {r['ARI']:.2f}, NMI {r['NMI']:.2f} ({r['n_clusters']} clusters)")
    for target in ("lineage", "label"):
        res = benchmark(a, target)
        print(f"\n{target} prediction (5-fold CV), majority baseline {res['majority baseline']:.3f}")
        for k, v in res.items():
            if isinstance(v, dict) and not k.startswith("_"):
                print(f"  {k:20s} acc {v['accuracy']:.3f}  balanced acc {v['balanced_accuracy']:.3f}  macro-F1 {v['macro_F1']:.3f}")
        if target == "lineage":
            bench = res
    top, b = marker_table(a)
    print("\nTop Wilcoxon markers per lineage:", {k: v for k, v in top.items()})
    figures(a, bench, b, out)


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["../../assets"]))
