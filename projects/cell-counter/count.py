"""Count cells in SYNTHETIC fluorescence images with a watershed pipeline."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
OUT = Path(__file__).resolve().parents[2] / "assets"
from scipy import ndimage as ndi
from skimage.draw import disk
from skimage.filters import gaussian, threshold_otsu
from skimage.feature import peak_local_max
from skimage.segmentation import watershed, find_boundaries

def make(rng, n):
    img = np.zeros((384, 384)); centers = []
    while len(centers) < n:
        c = rng.uniform(15, 369, 2); r = rng.uniform(8, 13)
        if all(np.linalg.norm(c - d) > 14 for d in centers):
            centers.append(c); rr, cc = disk(c, r, shape=img.shape); img[rr, cc] = rng.uniform(.5, 1)
    return np.clip(gaussian(img, 1.5) + rng.normal(0, .08, img.shape), 0, 1)

def segment(img):
    s = gaussian(img, 2); mask = s > threshold_otsu(s)
    dist = ndi.distance_transform_edt(mask)
    peaks = peak_local_max(dist, min_distance=7, labels=ndi.label(mask)[0], exclude_border=False)
    seeds = np.zeros(img.shape, int)
    for i, (r, c) in enumerate(peaks, 1): seeds[r, c] = i
    return watershed(-dist, seeds, mask=mask)

rng = np.random.default_rng(0); errs = []
for k in range(50):
    n = int(rng.integers(30, 90)); img = make(rng, n); lab = segment(img)
    errs.append(abs(lab.max() - n) / n)
    if k == 0:
        rgb = np.dstack([img]*3); rgb[find_boundaries(lab)] = (0, 1, .8)
        plt.imsave(OUT / "cells.png", rgb)
print(f"mean absolute count error {100*np.mean(errs):.1f}% over 50 images")
