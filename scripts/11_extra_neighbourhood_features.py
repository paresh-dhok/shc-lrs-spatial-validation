"""Compare the four LRS features with a richer set of neighbourhood features (tuned LightGBM, seed 42).

Rich set: distance-weighted mean and nearest value of all four nutrients, SD of the target, log distance to the
nearest and mean distance to the k neighbours, neighbours' pH and EC and the difference to the sample's own, a mean of
neighbours with similar pH and EC, shares of neighbours below / within / above the SHC rating limits, weighted means of
the 5 and 30 nearest, and the number of samples within 500 m and 2 km. Neighbour information always comes from the
training part only. Designs: random 70/30 and spatial 10 km blocks.

Output: RESULTS_DIR/extra_neighbourhood_features.csv
"""
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMRegressor
from scipy.spatial import cKDTree
from sklearn.model_selection import GroupKFold, train_test_split

from common import RESULTS_DIR, SEED, TARGETS, lightgbm_settings, load_model_data, lrs_features, metrics

RATING = {"N": (280, 560), "P": (10, 24.6), "K": (108, 280), "OC": (0.5, 0.75)}   # SHC low / medium / high limits
d, X, P, G10 = load_model_data()
Y_LOG = np.log1p(d[TARGETS].to_numpy(float))
PH_EC = d[["pH", "EC"]].to_numpy(float)
TUNED = {t: lightgbm_settings(t) for t in TARGETS}


def rich_features(tr, q, t, k, self_query):
    ti = TARGETS.index(t)
    kmax = max(k, 30)
    tree = cKDTree(P[tr])
    dist, i = tree.query(P[q], k=kmax + 1 if self_query else kmax)
    if self_query:
        dist, i = dist[:, 1:], i[:, 1:]
    dist = np.maximum(dist, 1.0)
    ref = tr[i]
    dk, rk = dist[:, :k], ref[:, :k]
    w = 1 / dk
    V = Y_LOG[rk]
    idw_all = (w[..., None] * V).sum(1) / w.sum(1)[:, None]
    near_all = V[:, 0, :]
    sd_t = V[:, :, ti].std(1)
    nb_pe = (w[..., None] * PH_EC[rk]).sum(1) / w.sum(1)[:, None]
    diff_pe = PH_EC[q] - nb_pe
    sim = (np.exp(-np.abs(PH_EC[rk][..., 0] - PH_EC[q][:, None, 0]) / 0.5)
           * np.exp(-np.abs(np.log1p(PH_EC[rk][..., 1]) - np.log1p(PH_EC[q][:, None, 1])) / 0.3))
    ws = w * sim
    sim_mean = (ws * V[:, :, ti]).sum(1) / np.maximum(ws.sum(1), 1e-12)
    a, b = RATING[t]
    raw = np.expm1(V[:, :, ti])
    shares = np.c_[(raw < a).mean(1), ((raw >= a) & (raw <= b)).mean(1), (raw > b).mean(1)]
    w5, w30 = 1 / dist[:, :5], 1 / dist[:, :30]
    m5 = (w5 * Y_LOG[ref[:, :5], ti]).sum(1) / w5.sum(1)
    m30 = (w30 * Y_LOG[ref[:, :30], ti]).sum(1) / w30.sum(1)
    dens = np.c_[[tree.query_ball_point(P[q], r, return_length=True) for r in (500, 2000)]].T - (1 if self_query else 0)
    return np.c_[idw_all, near_all, sd_t, np.log(dk[:, 0]), np.log(dk.mean(1)), nb_pe, diff_pe, sim_mean, shares, m5, m30, dens]


def basic_features(tr, q, t, k, self_query):
    return lrs_features(P[tr], d[t].to_numpy(float)[tr], P[q], self_query, k)


def fit_predict_fs(fs, t, tr, te):
    prm = dict(TUNED[t])
    k = prm.pop("k_nb")
    f = rich_features if fs == "rich" else basic_features
    y = d[t].to_numpy(float)
    Xtr, Xte = np.c_[X[tr], f(tr, tr, t, k, True)], np.c_[X[te], f(tr, te, t, k, False)]
    z = np.log1p(y[tr])
    mu, sd = z.mean(), z.std()
    m = LGBMRegressor(**prm, n_jobs=1, random_state=SEED, verbose=-1).fit(Xtr, (z - mu) / sd)
    return np.expm1(np.clip(m.predict(Xte) * sd + mu, z.min(), z.max())), Xtr.shape[1]


def task(t, fs, design):
    warnings.filterwarnings("ignore")
    y = d[t].to_numpy(float)
    if design == "random 70/30":
        tr, te = train_test_split(np.arange(len(y)), test_size=0.30, random_state=SEED)
        pred, nf = fit_predict_fs(fs, t, tr, te)
        yy = y[te]
    else:
        pred, yy = np.zeros(len(y)), y
        for a, b in GroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y, G10):
            pred[b], nf = fit_predict_fs(fs, t, a, b)
    return {"target": t, "features": "four LRS features" if fs == "basic" else "rich", "design": design, "n_inputs": nf, **metrics(yy, pred)}


if __name__ == "__main__":
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = pd.DataFrame(Parallel(n_jobs=16)(delayed(task)(t, fs, ds) for t in TARGETS for fs in ["basic", "rich"]
                                           for ds in ["random 70/30", "spatial 10 km CV"]))
    res.to_csv(RESULTS_DIR / "extra_neighbourhood_features.csv", index=False)
    print(f"Done in {(time.time() - t0) / 60:.1f} min")
    print(res.pivot_table(index=["design", "features"], columns="target", values="R2")[TARGETS].round(3).to_string())
