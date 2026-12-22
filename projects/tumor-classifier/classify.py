"""Breast tumor classification on the public Wisconsin Diagnostic dataset. Educational, not clinical."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
OUT = Path(__file__).resolve().parents[2] / "assets"
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix

X, y = load_breast_cancer(return_X_y=True)
y = 1 - y  # 1 = malignant
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, stratify=y, random_state=0)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
# choose the threshold on training folds only, targeting 98% sensitivity
cv = cross_val_predict(model, Xtr, ytr, cv=5, method="predict_proba")[:, 1]
fpr, tpr, th = roc_curve(ytr, cv)
t = th[np.argmax(tpr >= .98)]
p = model.fit(Xtr, ytr).predict_proba(Xte)[:, 1]
tn, fp, fn, tp = confusion_matrix(yte, p >= t).ravel()
auc = roc_auc_score(yte, p)
print(f"AUC {auc:.3f} sensitivity {tp/(tp+fn):.3f} specificity {tn/(tn+fp):.3f} n={len(yte)}")
plt.figure(figsize=(5, 4)); a, b, _ = roc_curve(yte, p); plt.plot(a, b)
plt.plot(fp/(fp+tn), tp/(tp+fn), "o"); plt.xlabel("False positive rate"); plt.ylabel("Sensitivity")
plt.title(f"Test ROC, AUC = {auc:.3f}"); plt.savefig(OUT / "tumor.png", dpi=140, bbox_inches="tight")
