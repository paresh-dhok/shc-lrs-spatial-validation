"""Step 1. Keep the Maharashtra records (state code 27) of the all-India Soil Health Card file.

Input : the SHC records file (see data/README.md), either
        - the GeoJSON-lines file of the release (one feature per line, after extracting the .7z archive), or
        - a GeoParquet copy of it (geometry as WKB points).
Output: DATA_DIR/maharashtra_raw.parquet (one row per record; longitude and latitude decoded from the geometry)

Usage : python 01_extract_maharashtra.py <path to SLUSI_SHC.geojsonl or .parquet>
"""
import json
import sys
import time

import numpy as np
import pandas as pd

from common import DATA_DIR

KEEP = ["id", "sid", "did", "VILLAGE", "date", "cycle", "N", "P", "K", "OC", "pH", "EC"]


def from_geojsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip().rstrip(",")
            if not line.startswith("{"):
                continue
            ft = json.loads(line)
            p = ft.get("properties") or {}
            if str(p.get("sid")) != "27":
                continue
            g = ft.get("geometry") or {}
            lon, lat = (g.get("coordinates") or [np.nan, np.nan])[:2]
            rows.append({**{k: p.get(k) for k in KEEP}, "longitude": lon, "latitude": lat})
    return pd.DataFrame(rows)


def from_parquet(path):
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    import shapely
    t = pq.read_table(path, columns=KEEP + ["geometry"])
    t = t.filter(pc.equal(t["sid"], "27"))
    g = shapely.from_wkb(t["geometry"].to_numpy(zero_copy_only=False))
    df = t.drop(["geometry"]).to_pandas()
    df["longitude"], df["latitude"] = shapely.get_x(g), shapely.get_y(g)
    return df


if __name__ == "__main__":
    src = sys.argv[1]
    t0 = time.time()
    mh = from_parquet(src) if src.lower().endswith(".parquet") else from_geojsonl(src)
    for c in ["sid", "did", "id"]:
        mh[c] = mh[c].astype(str)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    mh.to_parquet(DATA_DIR / "maharashtra_raw.parquet", index=False)
    print(f"Maharashtra records: {len(mh):,} | districts: {mh['did'].nunique()} | {time.time() - t0:.0f} s")
