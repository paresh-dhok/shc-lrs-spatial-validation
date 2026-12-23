"""Shared settings and functions used by the modelling scripts (10_*.py onwards).

Paths
-----
DATA_DIR    : folder with the parquet files written by scripts 01-07 (default: <repo>/data,
              or set the environment variable SHC_DATA_DIR).
RESULTS_DIR : folder for result tables and figures (default: <repo>/results, or SHC_RESULTS_DIR).
SETTINGS_DIR: selected hyperparameters reported in the paper (<repo>/settings).
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold, train_test_split

REPO = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("SHC_DATA_DIR", REPO / "data"))
RESULTS_DIR = Path(os.environ.get("SHC_RESULTS_DIR", REPO / "results"))
SETTINGS_DIR = REPO / "settings"

SEED = 42
TARGETS = ["N", "P", "K", "OC"]
BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]
INDICES = ["NDVI", "SAVI", "NBR2", "NDMI", "NDWI", "BSI", "NDRE", "CI", "BI", "RI",
           "R_B4B2", "R_B11B12", "R_B12B8", "R_B11B8", "R_B7B5", "R_B6B5"]
CLIMATE = ["ppt_annual", "ppt_monsoon", "tmax_mean", "tmin_mean", "tmean", "def_annual"]
FEATS = BANDS + INDICES + ["pH", "EC"] + ["elev"] + CLIMATE + ["longitude", "latitude"]   # 39 inputs
LRS_NAMES = ["lrs_idw_mean", "lrs_nearest_value", "lrs_nearest_dist", "lrs_sd"]
BLOCKS_KM = [10, 25, 50, 100]
DESIGNS = ["random 70/30", "random 80/20", "random 10-fold CV"] + [f"spatial {km} km CV" for km in BLOCKS_KM]
REGIONS = ["Vidarbha", "Marathwada", "North MH", "Western MH", "Konkan"]

# Starting LightGBM setting (trial 0 of the tuning; a conventional setting, not tuned)
DEFAULT_LGBM = dict(n_estimators=400, learning_rate=0.05, num_leaves=15, min_child_samples=20, subsample=0.8,
                    subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0, reg_alpha=0.0, max_depth=-1, k_nb=10)


def xy(lon, lat):
    """Approximate metric coordinates (m) from longitude and latitude (degrees)."""
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    return np.c_[lon * 111320 * np.cos(np.deg2rad(lat)), lat * 110574]


def load_model_data():
    """The 33,877 samples used in the paper, with elevation and climate attached.

    Elevation and climate were extracted at the 17,620 merged sites (scripts 05-07); each sample takes the values of
    its nearest site, as in the paper.
    Returns the data frame, the input matrix X (39 inputs), the metric coordinates P and the 10 km block ids.
    """
    d = pd.read_parquet(DATA_DIR / "mh_model_dataset.parquet")
    reg = pd.read_parquet(DATA_DIR / "mh_candidates.parquet", columns=["id", "region"])
    d = d.merge(reg, on="id", how="left")
    sites = pd.read_parquet(DATA_DIR / "mh_final_dataset.parquet", columns=["id", "longitude", "latitude"])
    ctx = (pd.read_parquet(DATA_DIR / "mh_terrain.parquet").merge(pd.read_parquet(DATA_DIR / "mh_climate.parquet"), on="id")
           .merge(sites, on="id"))
    _, nn = cKDTree(xy(ctx.longitude, ctx.latitude)).query(xy(d.longitude, d.latitude))
    for c in ["elev"] + CLIMATE:
        d[c] = ctx[c].to_numpy()[nn]
    X = d[FEATS].to_numpy(float)
    P = xy(d.longitude, d.latitude)
    return d, X, P, blocks_km(P, 10)


def add_indices(df):
    """The 16 spectral indices of the paper from surface reflectance (Table 3)."""
    b = {k: df[k] for k in BANDS}
    nd = lambda x, y: (x - y) / (x + y)
    df["NDVI"] = nd(b["B08"], b["B04"])
    df["SAVI"] = 1.5 * (b["B08"] - b["B04"]) / (b["B08"] + b["B04"] + 0.5)
    df["NBR2"] = nd(b["B11"], b["B12"])
    df["NDMI"] = nd(b["B08"], b["B11"])
    df["NDWI"] = nd(b["B03"], b["B08"])
    df["BSI"] = ((b["B11"] + b["B04"]) - (b["B08"] + b["B02"])) / ((b["B11"] + b["B04"]) + (b["B08"] + b["B02"]))
    df["NDRE"] = nd(b["B8A"], b["B05"])
    df["CI"] = nd(b["B04"], b["B03"])
    df["BI"] = np.sqrt((b["B04"] ** 2 + b["B03"] ** 2) / 2)
    df["RI"] = b["B04"] ** 2 / (b["B02"] * b["B03"] ** 3)
    df["R_B4B2"] = b["B04"] / b["B02"]
    df["R_B11B12"] = b["B11"] / b["B12"]
    df["R_B12B8"] = b["B12"] / b["B08"]
    df["R_B11B8"] = b["B11"] / b["B08"]
    df["R_B7B5"] = b["B07"] / b["B05"]
    df["R_B6B5"] = b["B06"] / b["B05"]
    return df


def blocks_km(P, km):
    """Square spatial blocks of side km (block id per sample)."""
    s = km * 1000
    return pd.Series([f"{a}_{b}" for a, b in zip((P[:, 0] // s).astype(int), (P[:, 1] // s).astype(int))]).factorize()[0]


def lrs_features(P_ref, y_ref, P_q, self_query, k):
    """Local reference sample (LRS) features from the k nearest reference (training) samples.

    Returns four columns: inverse-distance-weighted mean of log1p(y) (weight 1/max(d, 1 m)), log1p(y) of the nearest
    sample, log1p(distance to the nearest sample in m) and the standard deviation of log1p(y) over the k samples.
    self_query=True when the query points are the reference points themselves (each excludes itself).
    """
    kk = k + 1 if self_query else k
    d, i = cKDTree(P_ref).query(P_q, k=kk)
    if self_query:
        d, i = d[:, 1:], i[:, 1:]
    w = 1 / np.maximum(d, 1.0)
    v = np.log1p(y_ref)[i]
    return np.c_[(w * v).sum(1) / w.sum(1), v[:, 0], np.log1p(d[:, 0]), v.std(1)]


def metrics(y, p):
    e = p - y
    rmse = np.sqrt(np.mean(e ** 2))
    return {"R2": r2_score(y, p), "RMSE": rmse, "MAE": np.mean(np.abs(e)), "bias": e.mean(),
            "RPIQ": (np.percentile(y, 75) - np.percentile(y, 25)) / rmse}


def splits(design, P, n, seed=SEED):
    """Train/test index pairs for one of the seven validation designs."""
    idx = np.arange(n)
    if design in ("random 70/30", "random 80/20"):
        return [train_test_split(idx, test_size=0.30 if "70" in design else 0.20, random_state=seed)]
    if design == "random 10-fold CV":
        return list(KFold(10, shuffle=True, random_state=seed).split(idx))
    km = int(design.split()[1])
    return list(GroupKFold(n_splits=5, shuffle=True, random_state=seed).split(idx, groups=blocks_km(P, km)))


# ------------------------------------------------------------------ models
HIDDEN = {"64-32": (64, 32), "128-64": (128, 64), "256-128": (256, 128), "128-64-32": (128, 64, 32)}


def make_model(name, prm, seed=SEED, n_jobs=2, gpu=None):
    """gpu=None: XGBoost and CatBoost use the GPU unless the environment variable SHC_CPU_ONLY=1 is set."""
    gpu = os.environ.get("SHC_CPU_ONLY") != "1" if gpu is None else gpu
    prm = dict(prm)
    if name == "LightGBM":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(**prm, n_jobs=n_jobs, random_state=seed, verbose=-1)
    if name == "Random Forest":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(**prm, n_jobs=n_jobs, random_state=seed)
    if name == "XGBoost":
        from xgboost import XGBRegressor
        return XGBRegressor(**prm, tree_method="hist", device="cuda" if gpu else "cpu", random_state=seed, verbosity=0)
    if name == "CatBoost":
        from catboost import CatBoostRegressor
        extra = dict(task_type="GPU", gpu_ram_part=0.2) if gpu else dict(thread_count=n_jobs)
        return CatBoostRegressor(**prm, **extra, random_seed=seed, verbose=0)
    if name == "MLP":
        from sklearn.neural_network import MLPRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        h = prm.pop("hidden")
        h = HIDDEN[h] if isinstance(h, str) else tuple(h)
        return make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=h, early_stopping=True, max_iter=300,
                                                            random_state=seed, **prm))
    raise ValueError(name)


def fit_predict(name, prm, X, P, y, tr, te, seed=SEED, n_jobs=2, cols=None, use_lrs=True):
    """Fit on rows tr and predict rows te.

    The target is modelled as standardised log1p(y); predictions are clipped to the training range and back-transformed.
    LRS features of both training and test rows come from the training rows only.
    """
    prm = dict(prm)
    k = prm.pop("k_nb")
    cols = list(range(X.shape[1])) if cols is None else cols
    Xtr, Xte = X[tr][:, cols], X[te][:, cols]
    if use_lrs:
        Xtr = np.c_[Xtr, lrs_features(P[tr], y[tr], P[tr], True, k)]
        Xte = np.c_[Xte, lrs_features(P[tr], y[tr], P[te], False, k)]
    z = np.log1p(y[tr])
    mu, sd = z.mean(), z.std()
    m = make_model(name, prm, seed, n_jobs).fit(Xtr, (z - mu) / sd)
    return np.expm1(np.clip(np.asarray(m.predict(Xte)).ravel() * sd + mu, z.min(), z.max()))


def evaluate_design(name, prm, X, P, y, design, seed=SEED, n_jobs=2, **kw):
    """Metrics for one design: holdout designs score the test set, CV designs the pooled out-of-fold predictions."""
    sp = splits(design, P, len(y), seed)
    if len(sp) == 1:
        tr, te = sp[0]
        return metrics(y[te], fit_predict(name, prm, X, P, y, tr, te, seed, n_jobs, **kw))
    pred = np.zeros(len(y))
    for tr, te in sp:
        pred[te] = fit_predict(name, prm, X, P, y, tr, te, seed, n_jobs, **kw)
    return metrics(y, pred)


def lightgbm_settings(target):
    """Tuned LightGBM setting of the paper (from script 10, stored in settings/)."""
    return json.load(open(SETTINGS_DIR / "lightgbm" / f"{target}.json"))["best_params"]
