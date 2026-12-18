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

