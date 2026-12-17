#!/usr/bin/env python
# coding: utf-8

# # 1. UMAP
# Calculate the UMAP embedding and save the coordinates.
# 
# UMAP is run on the first 50 PCs from notebook 0 (the same standardized profiles, denoised), one point per
# **well × timepoint**. UMAP is for *looking*: distances and cluster sizes in it are not quantitative, and it is not used
# for any test. The quantitative result for separation is the mAP in notebook 2.

# In[1]:


import json
import sys

import numpy as np
import pandas as pd
import umap
from nas_path_package.core import init_notebook

root_dir, in_notebook = init_notebook()
sys.path.insert(0, str(root_dir))
module = root_dir / "2.EDA"
results_dir = module / "results"

N_PCS_USED, N_NEIGHBORS, MIN_DIST, SEED = 50, 30, 0.1, 42
pcs = pd.read_parquet(results_dir / "pca_scores.parquet")
pc_cols = [f"PC{i + 1}" for i in range(N_PCS_USED)]
print(f"points {len(pcs):,} | PCs used {N_PCS_USED}")


# In[2]:


reducer = umap.UMAP(n_neighbors=N_NEIGHBORS, min_dist=MIN_DIST, n_components=2, metric="euclidean", random_state=SEED)
emb = reducer.fit_transform(pcs[pc_cols].to_numpy())
out = pcs[["Metadata_Well", "Metadata_Time", "treatment", "dose", "condition", "treatment_class", "role",
           "minutes_since_first_frame"]].copy()
out["UMAP1"], out["UMAP2"] = emb[:, 0], emb[:, 1]
out.to_parquet(results_dir / "umap_coordinates.parquet", index=False)
(results_dir / "umap_params.json").write_text(json.dumps({
    "input": f"first {N_PCS_USED} PCs of pca_scores.parquet", "n_neighbors": N_NEIGHBORS, "min_dist": MIN_DIST,
    "metric": "euclidean", "random_state": SEED, "umap_version": umap.__version__}, indent=2))
print(out.describe().loc[["min", "max"], ["UMAP1", "UMAP2"]].round(2))
assert np.isfinite(emb).all()
