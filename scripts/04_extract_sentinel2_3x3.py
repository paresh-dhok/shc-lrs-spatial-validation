"""Step 4. Read a 3 x 3 pixel window (30 m x 30 m, centred on the 10 m pixel holding the sample) from each scene.

The Planetary Computer data API computes the window statistics on the server, so only the summary values are
downloaded (median of the nine pixels for every band; count, majority, minimum and maximum of the scene
classification layer, SCL). Requests run in 16 threads; results are saved every 2,000 pairs, so an interrupted run
continues where it stopped.

Order of requests (only samples from January to May are read):
  round 1 : the closest scene of every sample (closest date, then lower cloud cover);
  retry   : failed requests are repeated once;
  round 2+: the next scene, only for samples whose window was not yet mostly bare soil (SCL majority = 5).

Input : DATA_DIR/mh_pairs.parquet
Output: DATA_DIR/mh_s2_3x3.parquet
"""
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache

import numpy as np
import pandas as pd
import requests
from pyproj import Transformer
from requests.adapters import HTTPAdapter

from common import DATA_DIR

S2_PATH = DATA_DIR / "mh_s2_3x3.parquet"
ASSETS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12", "SCL", "AOT", "WVP"]
STATS_API = "https://planetarycomputer.microsoft.com/api/data/v1/item/statistics"
HALF = 15                 # half-width of the window in m (3 x 3 pixels at 10 m)
WORKERS, CHUNK = 16, 2000

session = requests.Session()
session.mount("https://", HTTPAdapter(pool_connections=32, pool_maxsize=32))


@lru_cache(maxsize=None)
def to_utm(epsg):
    return Transformer.from_crs(4326, epsg, always_xy=True)


def window_feature_utm(tile, lon, lat):
    epsg = 32600 + int(tile[:2])                                      # UTM zone of the MGRS tile (northern hemisphere)
    x, y = to_utm(epsg).transform(lon, lat)
    cx, cy = np.floor(x / 10) * 10 + 5, np.floor(y / 10) * 10 + 5     # centre of the 10 m pixel holding the point
    ring = [[cx + dx, cy + dy] for dx, dy in [(-HALF, -HALF), (HALF, -HALF), (HALF, HALF), (-HALF, HALF), (-HALF, -HALF)]]
    return epsg, {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [ring]}}


def fetch_window(row):
    epsg, feat = window_feature_utm(row.mgrs_tile, row.longitude, row.latitude)
    params = ([("collection", "sentinel-2-l2a"), ("item", row.sentinel_scene_id)] + [("assets", a) for a in ASSETS]
              + [("coord_crs", f"EPSG:{epsg}"), ("dst_crs", f"EPSG:{epsg}"), ("width", 3), ("height", 3)])
    base = {"id": row.id, "sentinel_scene_id": row.sentinel_scene_id}
    last = ""
    for attempt in range(3):
        try:
            r = session.post(STATS_API, params=params, json=feat, timeout=(10, 30))
            if r.status_code == 200:
                j = r.json()
                stats = (j.get("properties") or j["features"][0]["properties"])["statistics"]
                out = {**base, "status": "ok"}
                for name, s in stats.items():
                    a = name.split("_")[0]
                    out[a] = s["median"]
                    out[f"n_{a}"] = s["count"]
                    if a == "SCL":
                        out.update(SCL_major=s["majority"], SCL_min=s["min"], SCL_max=s["max"])
                return out
            last = f"http {r.status_code}: {r.text[:120]}"
            if r.status_code not in (429, 500, 502, 503, 504):
                break
        except requests.RequestException as e:
            last = type(e).__name__
        time.sleep(2 * 2 ** attempt)
    return {**base, "status": f"failed: {last}"}


def run_chunks(todo, label):
    global done
    t0, n = time.time(), 0
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for s in range(0, len(todo), CHUNK):
            part = todo.iloc[s:s + CHUNK]
            res = pd.DataFrame([f.result() for f in as_completed([ex.submit(fetch_window, r) for r in part.itertuples(index=False)])])
            done = pd.concat([done, res], ignore_index=True)
            done.to_parquet(S2_PATH, index=False)
            n += len(part)
            print(f"  [{label}] {n:,}/{len(todo):,} | {n / (time.time() - t0):.1f} pairs/s | failed in chunk: {(res['status'] != 'ok').sum()}")


def pending(df):
    keys = set(zip(done["id"], done["sentinel_scene_id"])) if len(done) else set()
    return df[[k not in keys for k in zip(df["id"], df["sentinel_scene_id"])]]


def usable_ids():
    if not len(done):
        return set()
    return set(done.loc[done["status"].eq("ok") & (done["SCL_major"] == 5), "id"])


if __name__ == "__main__":
    pairs = pd.read_parquet(DATA_DIR / "mh_pairs.parquet")
    pairs["month"] = pairs["sample_date"].dt.month
    pairs["abs_dd"] = pairs["date_difference_days"].abs()
    pairs = pairs.sort_values(["id", "abs_dd", "scene_cloud_cover", "sentinel_scene_id"], kind="mergesort").reset_index(drop=True)
    pairs["rank"] = pairs.groupby("id").cumcount()
    done = pd.read_parquet(S2_PATH) if S2_PATH.exists() else pd.DataFrame()

    # round 1: closest scene
    run_chunks(pending(pairs[(pairs["rank"] == 0) & (pairs["month"] <= 5)]), "round 1")

    # retry failed requests once
    failed = done.loc[done["status"] != "ok", ["id", "sentinel_scene_id"]]
    done = done[done["status"] == "ok"].reset_index(drop=True)
    retry = pairs.merge(failed, on=["id", "sentinel_scene_id"])
    if len(retry):
        run_chunks(retry, "retry")

    # rounds 2+: next scene for samples that are not yet usable
    for rnd in range(1, int(pairs["rank"].max()) + 1):
        todo = pending(pairs[(pairs["rank"] == rnd) & (pairs["month"] <= 5) & ~pairs["id"].isin(usable_ids())])
        if len(todo):
            run_chunks(todo, f"round {rnd + 1}")

    ok = done["status"].eq("ok")
    print(f"Rows: {len(done):,} | failed: {(~ok).sum()} | samples with a mostly bare window: {len(usable_ids()):,}")
