"""Step 6. Merge samples within 30 m of each other into sites (17,620 sites in the paper).

These sites are used only to read elevation and climate (steps 7 and 8); every sample of the modelling data then takes
the values of its nearest site. Samples with OC <= 0.02 % or EC <= 0.005 dS/m are left out of the sites, chains of
samples linked within 30 m form one cluster, clusters of more than 10 samples are dropped, and each remaining cluster
is merged into one site (median values).

The site file used in the paper was built from an earlier intermediate version of the modelling data; applying this
rule to the final 33,877 samples gives 17,630 sites (the 17,620 sites of the paper plus 10 sites formed by 16 samples).
To reproduce the paper exactly, run with --paper-sites: the sites are then formed from the sample groups listed in
data/paper_sites.csv.

Input : DATA_DIR/mh_model_dataset.parquet (and data/paper_sites.csv with --paper-sites)
Output: DATA_DIR/mh_final_dataset.parquet
Usage : python 06_merge_sites.py [--paper-sites]
"""
import sys

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from common import BANDS, DATA_DIR, INDICES, REPO, add_indices, xy

SOIL = ["N", "P", "K", "OC", "pH", "EC"]
MAX_CLUSTER, RADIUS_M = 10, 30

if __name__ == "__main__":
    d = pd.read_parquet(DATA_DIR / "mh_model_dataset.parquet")
    if "--paper-sites" in sys.argv:
        groups = pd.read_csv(REPO / "data" / "paper_sites.csv", usecols=["ids_merged"])["ids_merged"].str.split(";")
        member = pd.DataFrame({"id": [i for g in groups for i in g],
                               "cluster": np.repeat(np.arange(len(groups)), groups.str.len())})
        d = d.merge(member, on="id")
    else:
        d = d[(d["OC"] > 0.02) & (d["EC"] > 0.005)].copy()
        P = xy(d["longitude"], d["latitude"])
        close = cKDTree(P).query_pairs(RADIUS_M, output_type="ndarray")
        n = len(d)
        _, d["cluster"] = connected_components(coo_matrix((np.ones(len(close)), (close[:, 0], close[:, 1])), shape=(n, n)),
                                               directed=False)
        d["cluster_size"] = d.groupby("cluster")["id"].transform("size")
        d = d[d["cluster_size"] <= MAX_CLUSTER]

    num_cols = ["longitude", "latitude"] + SOIL + BANDS + ["AOT", "WVP", "date_difference_days"]
    g = d.groupby("cluster")
    final = g[num_cols].median()
    final["id"] = g["id"].first()
    final["ids_merged"] = g["id"].agg(";".join)
    final["n_merged"] = g.size()
    final["sample_date"] = g["sample_date"].min()
    final["sentinel_scene_id"] = g["sentinel_scene_id"].first()
    final = add_indices(final.reset_index(drop=True))
    cols = (["id", "ids_merged", "n_merged", "sample_date", "longitude", "latitude"] + SOIL
            + ["sentinel_scene_id", "date_difference_days"] + BANDS + ["AOT", "WVP"] + INDICES)
    final[cols].to_parquet(DATA_DIR / "mh_final_dataset.parquet", index=False)
    print(f"Sites: {len(final):,}")
