# Soil nutrient prediction from Soil Health Card records: random versus spatial validation

Code for the paper

> Dhok P, Mohite M, Salunkhe H, Aher H, Patel V, Pardeshi P. *Soil nutrient prediction with local reference samples
> from Soil Health Card records in Maharashtra, India: random versus spatial validation.* (under review)

The scripts rebuild the data set of 33,877 Soil Health Card (SHC) samples with a bare-soil Sentinel-2 window, compute
the local reference sample (LRS) features, and evaluate the models under random splits and under 10, 25, 50 and 100 km
spatial blocks.

## Contents

| Path | What it is |
|---|---|
| `scripts/common.py` | Inputs, LRS features, block assignment, the seven validation designs, model fitting and metrics |
| `scripts/01`–`08` | Data: SHC records → Sentinel-2 matching and 3 × 3 window extraction → cleaning → elevation and climate |
| `scripts/10`–`16` | Models and results (tuning, algorithms, designs, regions, distances, SHAP, nested tuning, figure) |
| `settings/` | The model settings selected in the paper (so the results can be reproduced without re-tuning) |
| `data/paper_sites.csv` | The 17,620 sites at which elevation and climate were read (see step 6) |
| `data/README.md` | Where to download the input data |

## Data

All inputs are open:

- **Soil Health Card records** (CC0): file `SLUSI_SHC.geojsonl.7z`, release `soil-health`, commit `799a0ac` of
  <https://github.com/ramSeraph/indian_land_features>, first published by the Soil and Land Use Survey of India
  (<https://slusi.da.gov.in>). See [`data/README.md`](data/README.md).
- **Sentinel-2 L2A**, **Copernicus DEM GLO-30** and **TerraClimate**: read from the Microsoft Planetary Computer
  (<https://planetarycomputer.microsoft.com>) by scripts 03, 04, 07 and 08. No account or key is needed.

The data files are not stored in this repository; the scripts write them to `data/` (or to the folder given by the
environment variable `SHC_DATA_DIR`). Results go to `results/` (or `SHC_RESULTS_DIR`).

## Installation

Python 3.13 was used. Install the packages with

```
pip install -r requirements.txt
```

XGBoost and CatBoost were run on an NVIDIA GPU (CUDA). Without a GPU, set `SHC_CPU_ONLY=1` (or use `--cpu` with
script 12); results can then differ slightly from the paper.

## How to run

Run the scripts from the `scripts/` folder, in this order.

| Step | Script | Output | Notes |
|---|---|---|---|
| 1 | `01_extract_maharashtra.py <SHC file>` | `maharashtra_raw.parquet` (355,562 records) | |
| 2 | `02_select_candidates.py` | `mh_candidates.parquet` (91,818) | own GPS point, valid date, inside the state, numeric N/P/K, January–June |
| 3 | `03_match_scenes.py` | `mh_scenes.parquet`, `mh_pairs.parquet` | Sentinel-2 scenes within ±3 days, inside the footprint |
| 4 | `04_extract_sentinel2_3x3.py` | `mh_s2_3x3.parquet` | about 1 h with 16 threads; resumes after an interruption |
| 5 | `05_build_model_dataset.py` | `mh_model_dataset.parquet` (33,877) | all nine pixels bare soil, value limits, reflectance, indices |
| 6 | `06_merge_sites.py --paper-sites` | `mh_final_dataset.parquet` (17,620 sites) | see the note below |
| 7 | `07_terrain.py` | `mh_terrain.parquet` | elevation |
| 8 | `08_climate.py` | `mh_climate.parquet` | 2011–2020 averages |
| 10 | `10_tune_lightgbm.py` | `results/lightgbm_tuning/` | 80 trials per nutrient |
| 11 | `11_extra_neighbourhood_features.py` | `results/extra_neighbourhood_features.csv` | four LRS features vs a richer set |
| 12 | `12_compare_algorithms.py [--paper-settings]` | `results/algorithms/` | five algorithms × seven designs; tuning takes about 9 h on the hardware below |
| 13 | `13_regions_and_distances.py` | `results/regional_lightgbm.csv`, `results/train_test_distance.csv` | |
| 14 | `14_final_model.py` | `results/final_model/` | five seeds, SHAP, input groups, map |
| 15 | `15_nested_spatial_tuning.py` | `results/nested_spatial.csv` | |
| 16 | `16_figure_measured_vs_predicted.py` | `results/figures/` | |

Scripts 11 and 13–16 use the settings in `settings/lightgbm/`; script 12 with `--paper-settings` evaluates the settings
in `settings/benchmark_tuned/` without tuning. To use your own tuning results instead, copy them into `settings/`.

The paper's runs used a laptop with an Intel Core Ultra 9 185H (22 threads), 64 GB RAM and an NVIDIA RTX 4070 (8 GB).

### Notes on reproducibility

- **Step 6.** The site file of the paper was built from an earlier intermediate version of the modelling data. Applying
  the merging rule to the final 33,877 samples gives 17,630 sites (10 additional sites formed by 16 samples).
  `--paper-sites` rebuilds exactly the 17,620 sites of the paper from `data/paper_sites.csv`; without it, the rule is
  applied as described. The sites are used only to read elevation and climate.
- **Steps 3 and 4** depend on the Planetary Computer archive at the time of download (September–October 2026). If scenes
  are reprocessed or the API changes, a new download can differ slightly.
- **Seeds.** All splits, block assignments and models use seed 42 unless stated (the headline results also use seeds
  7, 13, 99 and 2024).

## Licence

Code: MIT licence (see [`LICENSE`](LICENSE)). The input data keep their own licences (SHC records: CC0).

## Citation

Please cite the paper (details will be added on publication) and this code (see [`CITATION.cff`](CITATION.cff)).
