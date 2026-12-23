"""Measured against predicted values (tuned LightGBM, seed 42): random 70/30 test set and spatial 10 km CV.

Output: RESULTS_DIR/figures/measured_vs_predicted.pdf and .png (174 mm wide, 600 dpi)
"""
import matplotlib
import numpy as np
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, train_test_split

from common import RESULTS_DIR, SEED, TARGETS, fit_predict, lightgbm_settings, load_model_data

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

UNITS = {"N": "kg ha$^{-1}$", "P": "kg ha$^{-1}$", "K": "kg ha$^{-1}$", "OC": "%"}
NAMES = {"N": "Available N", "P": "Available P", "K": "Available K", "OC": "Organic carbon"}

if __name__ == "__main__":
    d, X, P, G10 = load_model_data()
    pairs = {}
    for t in TARGETS:
        prm, y = lightgbm_settings(t), d[t].to_numpy(float)
        idx = np.arange(len(y))
        tr, te = train_test_split(idx, test_size=0.30, random_state=SEED)
        oof = np.zeros(len(y))
        for a, b in GroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(idx, y, G10):
            oof[b] = fit_predict("LightGBM", prm, X, P, y, a, b, n_jobs=8)
        pairs[t] = [(y[te], fit_predict("LightGBM", prm, X, P, y, tr, te, n_jobs=8)), (y, oof)]
        print(f"{t}: random 70/30 R2 = {r2_score(*pairs[t][0]):.3f} | spatial 10 km R2 = {r2_score(*pairs[t][1]):.3f}")

    plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6})
    fig, axes = plt.subplots(2, 4, figsize=(174 / 25.4, 4.0), constrained_layout=True)
    rows = ["Random 70/30", "Spatial 10 km"]
    for j, t in enumerate(TARGETS):
        for i in range(2):
            ax = axes[i, j]
            yy, pp = pairs[t][i]
            hi = np.percentile(np.r_[yy, pp], 99.5)
            ax.hexbin(yy, pp, gridsize=40, extent=(0, hi, 0, hi), bins="log", mincnt=1, cmap="Blues", linewidths=0, rasterized=True)
            ax.plot([0, hi], [0, hi], color="#444444", lw=0.7, ls="--")
            ax.set_xlim(0, hi)
            ax.set_ylim(0, hi)
            ax.set_aspect("equal")
            ax.locator_params(nbins=4)
            ax.text(0.04, 0.96, f"n = {len(yy):,}", transform=ax.transAxes, va="top", fontsize=7.5)
            ax.text(-0.30, 1.04, f"({'abcdefgh'[i * 4 + j]})", transform=ax.transAxes, fontsize=9, fontweight="bold")
            if i == 0:
                ax.set_title(f"{NAMES[t]} ({UNITS[t]})")
            ax.set_xlabel("Measured")
            ax.set_ylabel(f"{rows[i]}\nPredicted" if j == 0 else "Predicted")
    out = RESULTS_DIR / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "measured_vs_predicted.pdf", dpi=600)
    fig.savefig(out / "measured_vs_predicted.png", dpi=600)
