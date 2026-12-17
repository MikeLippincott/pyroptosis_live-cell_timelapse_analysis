#!/usr/bin/env python
# coding: utf-8

# # 1. UMAP
# Calculate the UMAP embedding and save the coordinates.
#
# Two embeddings, one point per **well × timepoint**: (1) UMAP on the first 50 PCs from notebook 0 (the standardized profiles, denoised),
# and (2) UMAP on **all** standardized features (every feature of the profile, no PCA step), so that nothing the PCA discarded is hidden. UMAP is for *looking*: distances and cluster sizes in it are not quantitative, and it is not used
# for any test. The quantitative result for separation is the mAP in notebook 2.

# In[1]:

import json
import sys

import numpy as np
import pandas as pd
import umap
from nas_path_package.core import init_notebook
from sklearn.preprocessing import StandardScaler

root_dir, in_notebook = init_notebook()
sys.path.insert(0, str(root_dir))
module = root_dir / "2.EDA"
results_dir = module / "results"
results_dir.mkdir(exist_ok=True)

N_PCS_USED, N_NEIGHBORS, MIN_DIST, SEED = 50, 30, 0.1, 42
pcs = pd.read_parquet(results_dir / "pca_scores.parquet")
pc_cols = [f"PC{i + 1}" for i in range(N_PCS_USED)]
print(f"points {len(pcs):,} | PCs used {N_PCS_USED}")

# All standardized features, in the same row order as the PCA (notebook 0: same window, same standardization).
from utils.profiles import apply_window, load_window
interim = root_dir / "data" / "interim"
wells = apply_window(pd.read_parquet(interim / "well_level_feature_selected.parquet"), load_window(root_dir))
manifest = pd.read_parquet(interim / "feature_manifest.parquet")
features = manifest.loc[~manifest["id_like"], "feature"].tolist()
assert (wells[["Metadata_Well", "Metadata_Time"]].to_numpy() == pcs[["Metadata_Well", "Metadata_Time"]].to_numpy()).all(), "row order differs from the PCA"
Z = StandardScaler().fit_transform(wells[features].to_numpy(dtype=float))
print(f"all-feature matrix {Z.shape}")

# In[2]:

reducer = umap.UMAP(n_neighbors=N_NEIGHBORS, min_dist=MIN_DIST, n_components=2, metric="euclidean", random_state=SEED)
emb = reducer.fit_transform(pcs[pc_cols].to_numpy())
out = pcs[["Metadata_Well", "Metadata_Time", "treatment", "dose", "condition", "treatment_class", "role",
           "minutes_since_first_frame"]].copy()
out["UMAP1"], out["UMAP2"] = emb[:, 0], emb[:, 1]
emb_all = umap.UMAP(n_neighbors=N_NEIGHBORS, min_dist=MIN_DIST, n_components=2, metric="euclidean", random_state=SEED).fit_transform(Z)
out["UMAPall1"], out["UMAPall2"] = emb_all[:, 0], emb_all[:, 1]
out.to_parquet(results_dir / "umap_coordinates.parquet", index=False)
(results_dir / "umap_params.json").write_text(json.dumps({
    "input": f"first {N_PCS_USED} PCs of pca_scores.parquet (UMAP1, UMAP2); all {len(features)} standardized features (UMAPall1, UMAPall2)", "n_neighbors": N_NEIGHBORS, "min_dist": MIN_DIST,
    "metric": "euclidean", "random_state": SEED, "umap_version": umap.__version__}, indent=2))
print(out.describe().loc[["min", "max"], ["UMAP1", "UMAP2"]].round(2))
assert np.isfinite(emb).all() and np.isfinite(emb_all).all()
