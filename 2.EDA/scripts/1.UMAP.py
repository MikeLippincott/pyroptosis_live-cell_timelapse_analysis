#!/usr/bin/env python
# coding: utf-8

# # 1. UMAP
# Calculate the UMAP embedding on all normalized features and save the coordinates.
# 
# UMAP is run directly on the normalized feature-selected profiles (same window and features as notebook 0), one point per
# **well × timepoint**. UMAP is for *looking*: distances and cluster sizes in it are not quantitative, and it is not used
# for any test. The quantitative result for separation is the mAP in notebook 2.
# 

# In[ ]:


import json
import sys

import numpy as np
import pandas as pd
import umap
from nas_path_package.core import init_notebook

root_dir, in_notebook = init_notebook()
sys.path.insert(0, str(root_dir))
from utils.profiles import apply_window, load_window, minutes_since_first_frame

module = root_dir / "2.EDA"
results_dir = module / "results"
results_dir.mkdir(exist_ok=True)
interim = root_dir / "data" / "interim"

N_NEIGHBORS, MIN_DIST, SEED = 30, 0.1, 42
cache_files = [results_dir / "umap_coordinates.parquet", results_dir / "umap_params.json"]
USE_CACHE = all(p.is_file() for p in cache_files)
if USE_CACHE:
    print("Using cached UMAP results in", results_dir)
else:
    wells = apply_window(pd.read_parquet(interim / "well_level_feature_selected.parquet"), load_window(root_dir))
    manifest = pd.read_parquet(interim / "feature_manifest.parquet")
    features = manifest.loc[~manifest["id_like"], "feature"].tolist()
    X = wells[features].to_numpy(dtype=float)
    assert np.isfinite(X).all()
    print(f"points {len(wells):,} | features {len(features)}")


# In[ ]:


if USE_CACHE:
    out = pd.read_parquet(results_dir / "umap_coordinates.parquet")
else:
    reducer = umap.UMAP(n_neighbors=N_NEIGHBORS, min_dist=MIN_DIST, n_components=2, metric="euclidean", random_state=SEED)
    emb = reducer.fit_transform(X)
    out = wells[["Metadata_Well", "Metadata_Time", "treatment", "dose", "condition", "treatment_class", "role"]].copy()
    out["minutes_since_first_frame"] = minutes_since_first_frame(out["Metadata_Time"]).to_numpy()
    out["UMAP1"], out["UMAP2"] = emb[:, 0], emb[:, 1]
    out.to_parquet(results_dir / "umap_coordinates.parquet", index=False)
    (results_dir / "umap_params.json").write_text(json.dumps({
        "input": f"all {len(features)} normalized features from well_level_feature_selected.parquet",
        "n_neighbors": N_NEIGHBORS, "min_dist": MIN_DIST,
        "metric": "euclidean", "random_state": SEED, "umap_version": umap.__version__
    }, indent=2))
    assert np.isfinite(emb).all()
print(out.describe().loc[["min", "max"], ["UMAP1", "UMAP2"]].round(2))

