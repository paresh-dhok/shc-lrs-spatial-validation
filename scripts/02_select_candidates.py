"""Step 2. Select the records that can be matched to Sentinel-2.

A record is kept if
  - it is the only record at its GPS point (records that share a point with any other record are all dropped),
  - its date can be read,
  - it lies inside the bounding box of the state (lon 72.6-80.9, lat 15.6-22.1),
  - N, P and K are numeric,
  - it was sampled between January and June.
Each record gets its region (from the district code) and its Sentinel-2 MGRS tile.

Input : DATA_DIR/maharashtra_raw.parquet
Output: DATA_DIR/mh_candidates.parquet
"""
import mgrs
import pandas as pd

from common import DATA_DIR

# District code (as in the SHC "did" field) -> region used in the paper
REGION = {
    **dict.fromkeys(["468", "467", "472", "499", "500", "484", "498", "471", "476", "473", "475"], "Vidarbha"),
    **dict.fromkeys(["469", "479", "470", "481", "488", "485", "489", "477"], "Marathwada"),
    **dict.fromkeys(["487", "474", "486", "478", "466"], "North MH"),
    **dict.fromkeys(["490", "494", "493", "496", "480"], "Western MH"),
    **dict.fromkeys(["497", "665", "491", "492", "495"], "Konkan"),
}

if __name__ == "__main__":
    base = pd.read_parquet(DATA_DIR / "maharashtra_raw.parquet")
    base["sample_date"] = pd.to_datetime(base["date"], format="%m/%d/%y, %I:%M %p", errors="coerce")
    lon, lat = base["longitude"], base["latitude"]
    outside = ~((lon >= 72.6) & (lon <= 80.9) & (lat >= 15.6) & (lat <= 22.1))
    n_at_point = base.groupby(["longitude", "latitude"])["id"].transform("size")
    has_npk = base[["N", "P", "K"]].apply(pd.to_numeric, errors="coerce").notna().all(axis=1)
    eligible = base[(n_at_point == 1) & base["sample_date"].notna() & ~outside & has_npk]
    print(f"Records: {len(base):,} | eligible (own GPS point, valid date, inside the state, numeric N/P/K): {len(eligible):,}")

    cand = eligible[eligible["sample_date"].dt.month <= 6].copy()
    cand["region"] = cand["did"].map(REGION)
    m = mgrs.MGRS()
    cand["mgrs_tile"] = [m.toMGRS(la, lo, MGRSPrecision=0) for lo, la in zip(cand["longitude"], cand["latitude"])]
    cand.to_parquet(DATA_DIR / "mh_candidates.parquet", index=False)
    print(f"Candidates (January-June): {len(cand):,} | MGRS tiles: {cand['mgrs_tile'].nunique()}")
    print(cand["region"].value_counts().to_string())
