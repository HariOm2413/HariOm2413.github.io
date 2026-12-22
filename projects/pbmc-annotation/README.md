# Single-cell immune cell annotation (real data)

End-to-end analysis of real 10x Genomics peripheral blood mononuclear cells (PBMCs):
raw counts -> normalization -> PCA -> kNN graph -> Leiden clustering -> UMAP, then a
cross-validated benchmark of classifiers that predict cell type, and marker-gene checks.

Data: the 700-cell, 765-gene subset of the 68k PBMC dataset distributed with Scanpy
(`scanpy.datasets.pbmc68k_reduced`), using its raw integer counts and reference labels.

    pip install -r requirements.txt
    python pipeline.py      # prints metrics, writes figures to ../../assets
    python -m pytest

## Results
| Task (5-fold stratified CV) | Majority baseline | Logistic regression | Linear SVM | Random forest |
|---|---|---|---|---|
| 6 lineages, accuracy | 0.343 | 0.920 | 0.899 | 0.893 |
| 6 lineages, macro-F1 | | 0.927 | 0.899 | 0.903 |
| 10 detailed labels, accuracy | 0.343 | 0.849 | 0.803 | 0.807 |
| 10 detailed labels, macro-F1 | | 0.720 | 0.652 | 0.652 |

- Unsupervised Leiden clusters agree moderately with the reference labels (ARI 0.51, NMI 0.65).
- Wilcoxon marker genes recover canonical biology: NKG7 and GNLY (NK), CD3D and CD3E (T),
  CD79A and MS4A1 (B), HLA-DR genes and CST3 (antigen-presenting myeloid cells).

## Limits
- Small dataset (700 cells). Rare labels have 8 to 19 cells, so detailed-label scores are noisy.
- The 765 genes were selected as highly variable by the dataset authors using all cells, a mild
  leakage that cannot be undone here. Scaling is done inside each training fold; no hyperparameters were tuned.
- Reference labels are not ground truth. Most errors are Dendritic vs Monocyte, and the UMAP shows
  those two labels overlap in one myeloid cluster.
- Not benchmarked against published annotation tools or tested on an independent dataset.
