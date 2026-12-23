# Input data

The data files are not stored in this repository. Scripts 01–08 create them in this folder (or in the folder given by
the environment variable `SHC_DATA_DIR`).

## Soil Health Card records

- File: `SLUSI_SHC.geojsonl.7z`
- Source: release `soil-health` of <https://github.com/ramSeraph/indian_land_features>, commit `799a0ac`
- Licence: CC0 (public domain); the records were first published by the Soil and Land Use Survey of India
  (<https://slusi.da.gov.in>)

Extract the archive (for example with 7-Zip) and pass the extracted file to step 1:

```
python 01_extract_maharashtra.py path/to/SLUSI_SHC.geojsonl
```

Step 1 also accepts a GeoParquet copy of the same records (point geometry stored as WKB).

## Satellite, elevation and climate data

Read directly from the Microsoft Planetary Computer by steps 3, 4, 7 and 8 (no account needed):
Sentinel-2 L2A (`sentinel-2-l2a`), Copernicus DEM GLO-30 (`cop-dem-glo-30`) and TerraClimate (`terraclimate`).

## Files in this folder

| File | Content |
|---|---|
| `paper_sites.csv` | The 17,620 sites used in the paper to read elevation and climate: site id, the ids of the merged samples, number of samples, longitude and latitude (see step 6) |
