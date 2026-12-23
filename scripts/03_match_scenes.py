"""Step 3. Find Sentinel-2 L2A scenes within +/-3 days of each sample (Microsoft Planetary Computer STAC API).

One STAC search per MGRS tile (no cloud filter). A sample-scene pair is kept if the scene belongs to the sample's own
tile, its date is within +/-3 days of the sampling date and the sample lies inside the scene's valid-data footprint.

Input : DATA_DIR/mh_candidates.parquet
Output: DATA_DIR/mh_scenes.parquet (scene metadata), DATA_DIR/mh_pairs.parquet (sample-scene pairs)
"""
import time

import pandas as pd
import shapely
from pystac_client import Client
from shapely.geometry import shape

from common import DATA_DIR

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
WINDOW = 3   # days


def scene_tile(item):
    return item.properties.get("s2:mgrs_tile") or item.id.split("_")[5][1:]


if __name__ == "__main__":
    cand = pd.read_parquet(DATA_DIR / "mh_candidates.parquet")
    catalog = Client.open(STAC_URL)

    # ---- one search per tile ----
    scenes, t0 = {}, time.time()
    for k, (tile, tdf) in enumerate(cand.groupby("mgrs_tile"), 1):
        bbox = [tdf["longitude"].min(), tdf["latitude"].min(), tdf["longitude"].max(), tdf["latitude"].max()]
        start = (tdf["sample_date"].min() - pd.Timedelta(days=WINDOW)).strftime("%Y-%m-%d")
        end = (tdf["sample_date"].max() + pd.Timedelta(days=WINDOW)).strftime("%Y-%m-%d")
        for attempt in range(5):
            try:
                items = catalog.search(collections=["sentinel-2-l2a"], bbox=bbox, datetime=f"{start}/{end}", limit=1000).items()
                for it in items:
                    if scene_tile(it) == tile:
                        scenes[it.id] = {"sentinel_scene_id": it.id, "mgrs_tile": tile,
                                         "sentinel_datetime": pd.Timestamp(it.datetime).tz_convert(None),
                                         "scene_cloud_cover": it.properties.get("eo:cloud_cover"),
                                         "footprint": shapely.to_wkb(shape(it.geometry))}
                break
            except Exception as e:
                wait = 5 * 2 ** attempt
                print(f"  {tile}: {type(e).__name__} -> retry in {wait} s")
                time.sleep(wait)
        else:
            raise RuntimeError(f"Search failed for tile {tile}")
        if k % 10 == 0:
            print(f"  {k} tiles | {len(scenes):,} scenes | {time.time() - t0:.0f} s")
        time.sleep(0.25)
    sc_df = pd.DataFrame(scenes.values())
    sc_df.to_parquet(DATA_DIR / "mh_scenes.parquet", index=False)
    print(f"Scenes: {len(sc_df):,}")

    # ---- local matching: +/-3 days and point inside the footprint ----
    fp = dict(zip(sc_df["sentinel_scene_id"], shapely.from_wkb(sc_df["footprint"])))
    sc = sc_df.drop(columns="footprint")
    parts = []
    for tile, tdf in cand[["id", "sample_date", "longitude", "latitude", "mgrs_tile", "region"]].groupby("mgrs_tile"):
        mm = tdf.merge(sc[sc["mgrs_tile"] == tile], on="mgrs_tile")
        mm["date_difference_days"] = (mm["sentinel_datetime"].dt.normalize() - mm["sample_date"]).dt.days
        mm = mm[mm["date_difference_days"].abs() <= WINDOW]
        if len(mm):
            mm = mm[[shapely.contains_xy(fp[s], lo, la) for s, lo, la in
                     zip(mm["sentinel_scene_id"], mm["longitude"], mm["latitude"])]]
            parts.append(mm)
    pairs = pd.concat(parts, ignore_index=True)
    pairs.to_parquet(DATA_DIR / "mh_pairs.parquet", index=False)
    print(f"Pairs (+/-{WINDOW} days, inside footprint): {len(pairs):,} | samples with >= 1 pair: {pairs['id'].nunique():,}")
