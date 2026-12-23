"""Regional models and train-test distances (tuned LightGBM, seed 42).

  1. A separate model for each of the five regions, evaluated with a random 70/30 split and with 10, 25, 50 and
     100 km spatial blocks inside the region (blocks of the statewide grid; R2 against the mean of the evaluated
     samples of that region).
  2. For every design, the distance from each test sample to its nearest training sample.

Output: RESULTS_DIR/regional_lightgbm.csv, RESULTS_DIR/train_test_distance.csv
"""
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.spatial import cKDTree
from sklearn.model_selection import GroupKFold, train_test_split

from common import (BLOCKS_KM, DESIGNS, REGIONS, RESULTS_DIR, SEED, TARGETS, blocks_km, fit_predict, lightgbm_settings,
                    load_model_data, metrics, splits)

d, X, P, _ = load_model_data()
GB = {km: blocks_km(P, km) for km in BLOCKS_KM}
region = d["region"].to_numpy()


def region_job(rg, target):
    warnings.filterwarnings("ignore")
    idx = np.where(region == rg)[0]
    prm, y = lightgbm_settings(target), d[target].to_numpy(float)
    tr, te = train_test_split(np.arange(len(idx)), test_size=0.30, random_state=SEED)
    rows = [{"region": rg, "target": target, "n": len(idx), "design": "random 70/30",
             **metrics(y[idx][te], fit_predict("LightGBM", prm, X, P, y, idx[tr], idx[te]))}]
    for km in BLOCKS_KM:
        pred = np.zeros(len(idx))
        for a, b in GroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(idx, y[idx], GB[km][idx]):
            pred[b] = fit_predict("LightGBM", prm, X, P, y, idx[a], idx[b])
        rows.append({"region": rg, "target": target, "n": len(idx), "design": f"spatial {km} km CV", **metrics(y[idx], pred)})
    return rows


if __name__ == "__main__":
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rr = pd.DataFrame([r for lst in Parallel(n_jobs=10)(delayed(region_job)(rg, t) for rg in REGIONS for t in TARGETS) for r in lst])
    rr.to_csv(RESULTS_DIR / "regional_lightgbm.csv", index=False)
    print(rr.pivot_table(index=["region", "design"], columns="target", values="R2")[TARGETS].round(3).to_string(), "\n")

    rows = []
    for design in DESIGNS:
        dist = np.zeros(len(d))
        test_rows = []
        for tr, te in splits(design, P, len(d)):
            dist[te] = cKDTree(P[tr]).query(P[te])[0]
            test_rows.append(te)
        dd = dist[np.concatenate(test_rows)]
        rows.append({"design": design, "median_m": np.median(dd), "p25_m": np.percentile(dd, 25),
                     "p75_m": np.percentile(dd, 75), "share_within_100m_%": 100 * np.mean(dd <= 100)})
    dist = pd.DataFrame(rows)
    dist.to_csv(RESULTS_DIR / "train_test_distance.csv", index=False)
    print(dist.round(1).to_string(index=False))
