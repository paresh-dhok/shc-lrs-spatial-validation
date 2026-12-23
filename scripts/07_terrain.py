"""Step 7. Elevation at each site from the Copernicus DEM GLO-30 (Planetary Computer).

Only "elev" is used as a model input; the other terrain variables are computed on the same tiles for reference.

Input : DATA_DIR/mh_final_dataset.parquet
Output: DATA_DIR/mh_terrain.parquet
"""
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import planetary_computer as planetary
import rasterio
from pystac_client import Client
from rasterio.transform import rowcol
from scipy.ndimage import maximum_filter, minimum_filter, uniform_filter

from common import DATA_DIR

GDAL_OPTS = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                 GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES", GDAL_HTTP_MULTIPLEX="YES", GDAL_HTTP_VERSION="2")

sites = pd.read_parquet(DATA_DIR / "mh_final_dataset.parquet", columns=["id", "longitude", "latitude"])


def tile_features(item):
    b = item.bbox
    sel = sites[(sites.longitude >= b[0]) & (sites.longitude < b[2]) & (sites.latitude >= b[1]) & (sites.latitude < b[3])]
    if sel.empty:
        return None
    with rasterio.Env(**GDAL_OPTS), rasterio.open(item.assets["data"].href) as src:
        z, tr = src.read(1).astype("float64"), src.transform
    r, c = rowcol(tr, sel.longitude.to_numpy(), sel.latitude.to_numpy())
    r = np.clip(np.asarray(r), 0, z.shape[0] - 1)
    c = np.clip(np.asarray(c), 0, z.shape[1] - 1)
    dx = abs(tr.a) * 111320 * np.cos(np.deg2rad((b[1] + b[3]) / 2))
    dy = abs(tr.e) * 110574
    gy, gx = np.gradient(z, dy, dx)
    mean3, mean3_sq = uniform_filter(z, 3, mode="nearest"), uniform_filter(z * z, 3, mode="nearest")
    zmax, zmin = maximum_filter(z, 67, mode="nearest"), minimum_filter(z, 67, mode="nearest")
    feats = {"elev": z, "slope": np.degrees(np.arctan(np.hypot(gx, gy))),
             "tpi_150m": z - uniform_filter(z, 5, mode="nearest"), "tpi_500m": z - uniform_filter(z, 17, mode="nearest"),
             "tpi_1km": z - uniform_filter(z, 33, mode="nearest"), "rough_90m": np.sqrt(np.maximum(mean3_sq - mean3 ** 2, 0)),
             "relpos_2km": (z - zmin) / np.maximum(zmax - zmin, 1)}
    out = pd.DataFrame({"id": sel.id.to_numpy()})
    for k, v in feats.items():
        out[k] = v[r, c]
    return out


if __name__ == "__main__":
    catalog = Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=planetary.sign_inplace)
    bbox = [sites.longitude.min() - 0.01, sites.latitude.min() - 0.01, sites.longitude.max() + 0.01, sites.latitude.max() + 0.01]
    items = list(catalog.search(collections=["cop-dem-glo-30"], bbox=bbox).items())
    t0, parts = time.time(), []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for f in as_completed([ex.submit(tile_features, it) for it in items]):
            if (res := f.result()) is not None:
                parts.append(res)
    terrain = pd.concat(parts, ignore_index=True).drop_duplicates("id")
    terrain.to_parquet(DATA_DIR / "mh_terrain.parquet", index=False)
    print(f"Sites with terrain: {len(terrain):,} of {len(sites):,} | {time.time() - t0:.0f} s")
