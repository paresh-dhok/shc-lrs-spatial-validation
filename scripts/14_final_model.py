"""Results of the final model (tuned LightGBM, n = 33,877).

  (a) headline metrics: random 70/30 (train and test) and spatial 10 km CV, five seeds (mean and SD);
  (b) SHAP importance by input and input group (random 70/30 and spatial 10 km);
  (c) input-group test (without Sentinel-2, without LRS features, LRS only, Sentinel-2 + pH + EC only; seed 42);
  (d) study-area map of all samples.

Output: RESULTS_DIR/final_model/headline_5seeds.csv, headline_summary.csv, shap_inputs.csv, shap_groups.csv,
        input_groups.csv, study_area_map.png
"""
import warnings

import matplotlib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold, train_test_split

from common import (BANDS, CLIMATE, FEATS, INDICES, LRS_NAMES, RESULTS_DIR, SEED, TARGETS, lightgbm_settings, load_model_data,
                    lrs_features, metrics)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from lightgbm import LGBMRegressor  # noqa: E402

OUT = RESULTS_DIR / "final_model"
SEEDS = [42, 7, 13, 99, 2024]
GROUPS = {"Sentinel-2 bands": BANDS, "Spectral indices": INDICES, "pH, EC": ["pH", "EC"], "Elevation": ["elev"],
          "Climate": CLIMATE, "Coordinates": ["longitude", "latitude"], "LRS features": LRS_NAMES}
SETS = {"Full (39 inputs + LRS)": (FEATS, True),
        "Without Sentinel-2 (11 inputs + LRS)": ([f for f in FEATS if f not in BANDS + INDICES], True),
        "Without LRS (39 inputs)": (FEATS, False),
        "LRS only (4)": ([], True),
        "Sentinel-2 + pH, EC only (30)": (BANDS + INDICES + ["pH", "EC"], False)}
d, X, P, G10 = load_model_data()
TUNED = {t: lightgbm_settings(t) for t in TARGETS}


def fit_lgbm(t, tr, te, seed, cols=None, use_lrs=True, return_model=False):
    prm = dict(TUNED[t])
    k = prm.pop("k_nb")
    y = d[t].to_numpy(float)
    cols = list(range(len(FEATS))) if cols is None else cols
    Xtr, Xte = X[tr][:, cols], X[te][:, cols]
    if use_lrs:
        Xtr = np.c_[Xtr, lrs_features(P[tr], y[tr], P[tr], True, k)]
        Xte = np.c_[Xte, lrs_features(P[tr], y[tr], P[te], False, k)]
    z = np.log1p(y[tr])
    mu, sd = z.mean(), z.std()
    m = LGBMRegressor(**prm, n_jobs=2, random_state=seed, verbose=-1).fit(Xtr, (z - mu) / sd)
    back = lambda A: np.expm1(np.clip(m.predict(A) * sd + mu, z.min(), z.max()))
    return (back(Xte), back(Xtr), m, Xte) if return_model else back(Xte)


def headline(t, seed):
    warnings.filterwarnings("ignore")
    y = d[t].to_numpy(float)
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.30, random_state=seed)
    p_te, p_tr, _, _ = fit_lgbm(t, tr, te, seed, return_model=True)
    oof = np.zeros(len(y))
    for a, b in GroupKFold(n_splits=5, shuffle=True, random_state=seed).split(idx, y, G10):
        oof[b] = fit_lgbm(t, a, b, seed)
    return [{"target": t, "seed": seed, "evaluation": ev, "n": len(yy), **metrics(yy, pp)}
            for ev, yy, pp in [("random 70/30 train", y[tr], p_tr), ("random 70/30 test", y[te], p_te), ("spatial 10 km CV", y, oof)]]


def shap_task(t, design):
    warnings.filterwarnings("ignore")
    y = d[t].to_numpy(float)
    idx = np.arange(len(y))
    sp = ([train_test_split(idx, test_size=0.30, random_state=SEED)] if design == "random 70/30"
          else list(GroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(idx, y, G10)))
    sh = []
    for tr, te in sp:
        _, _, m, Xte = fit_lgbm(t, tr, te, SEED, return_model=True)
        sh.append(np.abs(m.predict(Xte, pred_contrib=True)[:, :-1]))
    a = np.vstack(sh).mean(0)
    return [{"target": t, "design": design, "input": n, "mean_abs_shap": v, "share_pct": 100 * v / a.sum()}
            for n, v in zip(FEATS + LRS_NAMES, a)]


def ablation(set_name, t, design):
    warnings.filterwarnings("ignore")
    feats, use_lrs = SETS[set_name]
    cols = [FEATS.index(f) for f in feats]
    y = d[t].to_numpy(float)
    idx = np.arange(len(y))
    if design == "random 70/30":
        tr, te = train_test_split(idx, test_size=0.30, random_state=SEED)
        yy, pp = y[te], fit_lgbm(t, tr, te, SEED, cols, use_lrs)
    else:
        pp, yy = np.zeros(len(y)), y
        for a, b in GroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(idx, y, G10):
            pp[b] = fit_lgbm(t, a, b, SEED, cols, use_lrs)
    return {"inputs": set_name, "target": t, "design": design, **metrics(yy, pp)}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    hd = pd.DataFrame([r for rows in Parallel(n_jobs=10)(delayed(headline)(t, s) for t in TARGETS for s in SEEDS) for r in rows])
    hd.to_csv(OUT / "headline_5seeds.csv", index=False)
    hd.groupby(["target", "evaluation"])[["R2", "RMSE", "MAE", "bias", "RPIQ"]].agg(["mean", "std"]).to_csv(OUT / "headline_summary.csv")
    print(hd.groupby(["evaluation", "target"])["R2"].agg(["mean", "std"]).unstack("target").round(3).to_string(), "\n")

    sh = pd.DataFrame([r for lst in Parallel(n_jobs=8)(delayed(shap_task)(t, ds) for t in TARGETS
                                                        for ds in ["random 70/30", "spatial 10 km CV"]) for r in lst])
    sh["group"] = sh["input"].map({f: g for g, fs in GROUPS.items() for f in fs})
    sh.to_csv(OUT / "shap_inputs.csv", index=False)
    shg = sh.groupby(["design", "target", "group"])["share_pct"].sum().unstack("target")[TARGETS]
    shg.to_csv(OUT / "shap_groups.csv")
    print(shg.round(1).to_string(), "\n")

    ab = pd.DataFrame(Parallel(n_jobs=10)(delayed(ablation)(s, t, ds) for s in SETS for t in TARGETS
                                          for ds in ["random 70/30", "spatial 10 km CV"]))
    ab.to_csv(OUT / "input_groups.csv", index=False)
    print(ab.pivot_table(index=["design", "inputs"], columns="target", values="R2")[TARGETS].round(3).to_string(), "\n")

    colours = {"Vidarbha": "#2a78d6", "Marathwada": "#eb6834", "North MH": "#1baf7a", "Western MH": "#eda100", "Konkan": "#e87ba4"}
    fig, ax = plt.subplots(figsize=(9, 6.5), constrained_layout=True)
    for r, c in colours.items():
        s = d[d["region"] == r]
        ax.scatter(s["longitude"], s["latitude"], s=2, c=c, alpha=0.6, linewidths=0, label=f"{r} (n = {len(s):,})", rasterized=True)
    ax.set_aspect(1 / np.cos(np.deg2rad(d["latitude"].mean())))
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.legend(markerscale=6, frameon=False, loc="lower right", fontsize=9)
    fig.savefig(OUT / "study_area_map.png", dpi=300)
    plt.close(fig)
