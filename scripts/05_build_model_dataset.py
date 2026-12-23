"""Step 5. Build the modelling data set (33,877 samples in the paper).

  1. keep windows in which all nine pixels are bare soil (SCL = 5) and every band has nine valid pixels;
  2. join the laboratory values (N, P, K, OC, pH, EC) of the sample;
  3. remove impossible laboratory values: keep 20 < N <= 1500 kg/ha, 1 < P <= 300 kg/ha, 20 < K <= 3000 kg/ha,
     0 < OC <= 5 %, 3.5 <= pH <= 10.5 and 0 < EC <= 10 dS/m;
  4. convert digital numbers to reflectance, (DN - 1000) / 10000, and drop windows with any band <= 0 or > 1;
  5. compute 16 spectral indices and drop samples with a non-finite index.

Input : DATA_DIR/mh_s2_3x3.parquet, mh_pairs.parquet, mh_candidates.parquet
Output: DATA_DIR/mh_model_dataset.parquet
"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from common import BANDS, DATA_DIR, INDICES, add_indices, xy

SOIL = ["N", "P", "K", "OC", "pH", "EC"]
LIMITS = {"N": (20, 1500), "P": (1, 300), "K": (20, 3000), "OC": (0, 5), "pH": (3.5, 10.5), "EC": (0, 10)}


if __name__ == "__main__":
    s2 = pd.read_parquet(DATA_DIR / "mh_s2_3x3.parquet")
    pairs = pd.read_parquet(DATA_DIR / "mh_pairs.parquet")
    cand = pd.read_parquet(DATA_DIR / "mh_candidates.parquet")

    u = s2[(s2["status"] == "ok") & (s2["SCL_min"] == 5) & (s2["SCL_max"] == 5)
           & (s2["n_B04"] == 9) & (s2["n_B11"] == 9) & (s2["n_SCL"] == 9)]
    u = u.merge(pairs[["id", "sentinel_scene_id", "sentinel_datetime", "date_difference_days"]], on=["id", "sentinel_scene_id"])
    print(f"All nine pixels bare soil, complete window: {len(u):,}")

    df = cand[["id", "sample_date", "longitude", "latitude"] + SOIL].merge(
        u[["id", "sentinel_scene_id", "sentinel_datetime", "date_difference_days"] + BANDS + ["AOT", "WVP"]], on="id")
    for c in SOIL:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    keep = {c: (df[c].between(lo, hi) if c == "pH" else (df[c] > lo) & (df[c] <= hi)) for c, (lo, hi) in LIMITS.items()}
    df = df[pd.concat(keep, axis=1).all(axis=1)].copy()
    print(f"After removing impossible laboratory values: {len(df):,}")

    df[BANDS] = (df[BANDS] - 1000) / 10000
    df["AOT"] = df["AOT"] / 1000
    df["WVP"] = df["WVP"] / 1000
    df = df[~((df[BANDS] <= 0).any(axis=1) | (df[BANDS] > 1).any(axis=1))].copy()
    print(f"After removing impossible reflectance: {len(df):,}")

    df = add_indices(df)
    df = df[np.isfinite(df[INDICES]).all(axis=1)].copy()
    print(f"After the index check: {len(df):,}")

    P = xy(df["longitude"], df["latitude"])
    close = cKDTree(P).query_pairs(30, output_type="ndarray")
    df["n_within_30m"] = np.bincount(close.ravel(), minlength=len(df)) if len(close) else 0
    df = df.reset_index(drop=True)
    df.to_parquet(DATA_DIR / "mh_model_dataset.parquet", index=False)
    print(f"Saved mh_model_dataset.parquet: {len(df):,} samples | with another sample within 30 m: {(df['n_within_30m'] > 0).sum():,}")
