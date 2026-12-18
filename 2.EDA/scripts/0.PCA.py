#!/usr/bin/env python
# coding: utf-8

# # 0. PCA
# Calculate the scree out to the top 100 PCs and save all PC dimensions.
# 
# **Input.** `data/interim/well_level_normalized.parquet` (one row per well × timepoint), restricted to the active
# analysis window (`config/analysis_window.json`). Object-identifier features are dropped; nothing else is removed.
# 
# **Method.** Features are used as provided (already normalized upstream) and decomposed with a full PCA.
# This PCA is **descriptive**. It is fitted on every well, labels are not used, and the components are not used as model
# inputs in module 4, so it cannot leak into a held-out evaluation.
# 
# **Caveat.** The feature-selected profiles were selected upstream on the whole plate. That is acceptable for exploration
# but is a mild source of optimism for the classifier in module 4 and is repeated there.

# In[ ]:


import json
import sys

import numpy as np
import pandas as pd
from nas_path_package.core import init_notebook
from sklearn.decomposition import PCA

root_dir, in_notebook = init_notebook()
sys.path.insert(0, str(root_dir))
from utils.profiles import apply_window, load_window, minutes_since_first_frame

module = root_dir / "2.EDA"
results_dir, figures_dir = module / "results", module / "figures"
results_dir.mkdir(exist_ok=True)
figures_dir.mkdir(exist_ok=True)
interim = root_dir / "data" / "interim"
window = load_window(root_dir)
N_PCS = 100

cache_files = [
    results_dir / "pca_scores.parquet",
    results_dir / "pca_loadings.parquet",
    results_dir / "pca_scree.csv",
    results_dir / "pca_params.json",
]
USE_CACHE = all(p.is_file() for p in cache_files)
if USE_CACHE:
    print("Using cached PCA results in", results_dir)


# In[ ]:


if not USE_CACHE:
    wells = apply_window(pd.read_parquet(interim / "well_level_feature_selected.parquet"), window)
    manifest = pd.read_parquet(interim / "feature_manifest.parquet")
    features = [c for c in manifest.loc[~manifest["id_like"] & ~manifest["non_finite"], "feature"] if c in wells.columns]
    print(f"window {window['start_timepoint']}-{window['end_timepoint']} | rows {len(wells):,} | wells {wells.Metadata_Well.nunique()} | features {len(features)}")
    X = wells[features].to_numpy(dtype=float)
    assert np.isfinite(X).all()
    pca = PCA(n_components=N_PCS, svd_solver="full", random_state=0).fit(X)
    scores = pca.transform(X)
    cum = np.cumsum(pca.explained_variance_ratio_)
    print(f"PC1 {pca.explained_variance_ratio_[0]:.1%} | PC1-2 {cum[1]:.1%} | PC1-10 {cum[9]:.1%} | PC1-50 {cum[49]:.1%} | PC1-100 {cum[99]:.1%}")
    print("PCs needed for 80% / 90% of variance:", int(np.searchsorted(cum, 0.80) + 1), "/", int(np.searchsorted(cum, 0.90) + 1))


# In[ ]:


if USE_CACHE:
    pcs = pd.read_parquet(results_dir / "pca_scores.parquet")
    loadings = pd.read_parquet(results_dir / "pca_loadings.parquet")
    print("loaded cached pca_scores.parquet", pcs.shape, "| pca_loadings.parquet", loadings.shape)
else:
    id_cols = ["Metadata_Well", "Metadata_Time", "treatment", "dose", "condition", "treatment_class", "role",
               "plate_row", "plate_col", "n_fov", "n_cells"]
    pc_names = [f"PC{i + 1}" for i in range(N_PCS)]
    pcs = pd.concat([wells[id_cols].reset_index(drop=True), pd.DataFrame(scores, columns=pc_names)], axis=1)
    pcs["minutes_since_first_frame"] = minutes_since_first_frame(pcs["Metadata_Time"]).to_numpy()
    scree = pd.DataFrame({"pc": np.arange(1, N_PCS + 1), "explained_variance_ratio": pca.explained_variance_ratio_,
                          "cumulative": cum})
    loadings = pd.DataFrame(pca.components_.T, index=features, columns=pc_names).rename_axis("feature").reset_index()

    pcs.to_parquet(results_dir / "pca_scores.parquet", index=False)
    loadings.to_parquet(results_dir / "pca_loadings.parquet", index=False)
    scree.to_csv(results_dir / "pca_scree.csv", index=False)
    (results_dir / "pca_params.json").write_text(json.dumps({
        "n_components": N_PCS, "n_features": len(features), "n_rows": len(wells),
        "window": {k: window[k] for k in ("start_timepoint", "end_timepoint")},
        "scaling": "none (upstream feature-selected normalized features)", "svd_solver": "full",
        "excluded_identifier_features": manifest.loc[manifest.id_like, "feature"].tolist()}, indent=2))
    print("saved pca_scores.parquet", pcs.shape, "| pca_loadings.parquet", loadings.shape)

