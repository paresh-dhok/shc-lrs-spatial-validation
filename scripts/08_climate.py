"""Step 8. Climate at each site from TerraClimate, 2011-2020 averages (Planetary Computer).

ppt_annual, def_annual: mean yearly totals; ppt_monsoon: mean June-September total; tmax_mean, tmin_mean: mean monthly
values; tmean = (tmax_mean + tmin_mean) / 2. Values are taken from the nearest TerraClimate cell.

Input : DATA_DIR/mh_final_dataset.parquet
Output: DATA_DIR/mh_climate.parquet
"""
import time

import pandas as pd
import planetary_computer as planetary
import xarray as xr
from pystac_client import Client

from common import DATA_DIR

if __name__ == "__main__":
    sites = pd.read_parquet(DATA_DIR / "mh_final_dataset.parquet", columns=["id", "longitude", "latitude"])
    lat_pts = xr.DataArray(sites["latitude"].to_numpy(), dims="site")
    lon_pts = xr.DataArray(sites["longitude"].to_numpy(), dims="site")
    cat = Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=planetary.sign_inplace)
    asset = cat.get_collection("terraclimate").assets["zarr-abfs"]
    ds = xr.open_dataset(asset.href, **asset.extra_fields["xarray:open_kwargs"])
    box = dict(lat=slice(22.3, 15.4), lon=slice(72.4, 81.1), time=slice("2011-01-01", "2020-12-31"))

    out, t0 = pd.DataFrame({"id": sites["id"]}), time.time()
    for var in ["ppt", "tmax", "tmin", "def"]:
        at = ds[var].sel(**box).load().sel(lat=lat_pts, lon=lon_pts, method="nearest")
        if var in ["ppt", "def"]:
            out[f"{var}_annual"] = (at.mean("time") * 12).to_numpy()
        else:
            out[f"{var}_mean"] = at.mean("time").to_numpy()
        if var == "ppt":
            jjas = at.where(at["time"].dt.month.isin([6, 7, 8, 9]), drop=True)
            out["ppt_monsoon"] = (jjas.mean("time") * 4).to_numpy()
        print(f"{var:<5} done | {time.time() - t0:.0f} s")
    out["tmean"] = (out["tmax_mean"] + out["tmin_mean"]) / 2
    out.to_parquet(DATA_DIR / "mh_climate.parquet", index=False)
    print(f"Saved mh_climate.parquet: {len(out):,} sites")
