#!/usr/bin/env python
# coding: utf-8

# # 3. prepare PCA and UMAP plot data
# Prepare `embedding_plot_data.csv` for R/ggplot2 plotting in `6.plot_EDA`, split into three equal time thirds so the
# time dimension is visible instead of overplotted.
# 

# In[ ]:


import sys

import numpy as np
import pandas as pd
from nas_path_package.core import init_notebook

root_dir, in_notebook = init_notebook()
sys.path.insert(0, str(root_dir))
from utils.modeling import N_SPLITS, SEED, assign_folds
from utils.profiles import MINUTES_PER_TIMEPOINT, load_window

module = root_dir / "2.EDA"
results_dir, figures_dir = module / "results", module / "figures"
results_dir.mkdir(exist_ok=True)
figures_dir.mkdir(exist_ok=True)
window = load_window(root_dir)
THIRDS = np.linspace(window["start_timepoint"] - 1, window["end_timepoint"], 4)

def thirds_label(t: pd.Series) -> pd.Series:
    cut = pd.cut(t, bins=THIRDS, labels=False, include_lowest=True)
    labs = [f"{(THIRDS[i] * MINUTES_PER_TIMEPOINT) / 60:.0f}-{(THIRDS[i + 1] * MINUTES_PER_TIMEPOINT) / 60:.0f} h" for i in range(3)]
    return cut.map(dict(enumerate(labs)))

pcs = pd.read_parquet(results_dir / "pca_scores.parquet", columns=["Metadata_Well", "Metadata_Time", "treatment", "condition",
                                                                    "treatment_class", "PC1", "PC2", "PC3"])
umap_df = pd.read_parquet(results_dir / "umap_coordinates.parquet")
emb = pcs.merge(umap_df[["Metadata_Well", "Metadata_Time", "UMAP1", "UMAP2"]], on=["Metadata_Well", "Metadata_Time"])
emb["time_third"] = thirds_label(emb["Metadata_Time"])
emb["hours_since_first_frame"] = (emb["Metadata_Time"] - 1) * MINUTES_PER_TIMEPOINT / 60
well_labels = emb.drop_duplicates("Metadata_Well").set_index("Metadata_Well")["treatment_class"]
folds = assign_folds(well_labels, n_splits=N_SPLITS, seed=SEED)
emb["cv_fold"] = emb["Metadata_Well"].map(folds).map(lambda k: f"Fold {k + 1}")
emb["train_test_split"] = np.where(emb["cv_fold"] == "Fold 1", "Test (Fold 1)", "Train (Folds 2-3)")
emb.to_csv(results_dir / "embedding_plot_data.csv", index=False)
print(emb.shape, emb["time_third"].unique().tolist())


# ## Consensus feature-selected profiles & Leiden feature clustering

# In[ ]:


import igraph as ig
import leidenalg
from sklearn.neighbors import NearestNeighbors
from utils.profiles import apply_window

interim = root_dir / "data/interim"
man = pd.read_parquet(interim / "feature_manifest.parquet")
fs_df = apply_window(pd.read_parquet(interim / "well_level_feature_selected.parquet"), window)
fs_feats = [c for c in man.loc[~man["id_like"] & ~man["non_finite"], "feature"] if c in fs_df.columns]

trt_order = ["DMSO", "Nigericin+LPS", "Flagellin", "Staurosporine", "Thapsigargin"]
consensus = (
    fs_df.loc[fs_df["treatment"].isin(trt_order)]
    .groupby(["treatment", "Metadata_Time"], as_index=False)[fs_feats]
    .median()
)
consensus["treatment"] = pd.Categorical(consensus["treatment"], categories=trt_order, ordered=True)
consensus = consensus.sort_values(["treatment", "Metadata_Time"]).reset_index(drop=True)
consensus["hours"] = (consensus["Metadata_Time"] - 1) * MINUTES_PER_TIMEPOINT / 60
consensus.to_parquet(results_dir / "fs_consensus_profiles.parquet", index=False)

# Leiden clustering on features (rows of consensus matrix)
M = consensus[fs_feats].to_numpy(dtype=float).T
nn = NearestNeighbors(n_neighbors=26, metric="cosine").fit(M)
dists, idxs = nn.kneighbors(M)
edge_weights = {}
for i in range(M.shape[0]):
    for j, d in zip(idxs[i, 1:], dists[i, 1:]):
        u, v = (i, int(j)) if i < int(j) else (int(j), i)
        w = max(0.0, 1.0 - float(d))
        if (u, v) not in edge_weights or w > edge_weights[(u, v)]:
            edge_weights[(u, v)] = w
g = ig.Graph(n=M.shape[0], edges=list(edge_weights.keys()), directed=False)
g.es["weight"] = list(edge_weights.values())
part = leidenalg.find_partition(
    g, leidenalg.RBConfigurationVertexPartition,
    weights="weight", resolution_parameter=0.5, seed=SEED
)
mem = np.array(part.membership)
sizes = pd.Series(mem).value_counts()
major = [c for c, n in sizes.items() if n >= 15]
if major:
    centroids = {c: M[mem == c].mean(axis=0) for c in major}
    c_mat = np.vstack([centroids[c] for c in major])
    c_norm = np.linalg.norm(c_mat, axis=1, keepdims=True) + 1e-12
    for idx in np.where(~np.isin(mem, major))[0]:
        v = M[idx] / (np.linalg.norm(M[idx]) + 1e-12)
        mem[idx] = major[int(np.argmax((c_mat / c_norm) @ v))]
sizes = pd.Series(mem).value_counts()
rank_map = {old: f"C{new + 1}" for new, old in enumerate(sizes.index)}

feat_clusters = pd.DataFrame({"feature": fs_feats, "leiden_cluster": [rank_map[c] for c in mem]})
feat_clusters = feat_clusters.merge(man[["feature", "compartment", "category", "channel", "family"]], on="feature", how="left")
feat_clusters["channel"] = feat_clusters["channel"].fillna("none")
feat_clusters.to_csv(results_dir / "fs_feature_clusters.csv", index=False)
print(f"consensus {consensus.shape} | leiden clusters {feat_clusters['leiden_cluster'].nunique()} | sizes:", feat_clusters["leiden_cluster"].value_counts().to_dict())

