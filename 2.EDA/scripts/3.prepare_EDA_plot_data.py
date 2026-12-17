#!/usr/bin/env python
# coding: utf-8

# # 3. plot PCA, UMAP and mAP
# Plot the PCA and UMAP embeddings, colored by treatment, and the mAP results. Every figure is drawn by R/ggplot2 from a
# CSV written here (the figure's source data), and the embeddings are split into three equal time thirds so that the
# time dimension is visible instead of overplotted.

# In[1]:

import sys

import numpy as np
import pandas as pd
from nas_path_package.core import init_notebook

root_dir, in_notebook = init_notebook()
sys.path.insert(0, str(root_dir))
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
emb = pcs.merge(umap_df[["Metadata_Well", "Metadata_Time", "UMAP1", "UMAP2", "UMAPall1", "UMAPall2"]], on=["Metadata_Well", "Metadata_Time"])
emb["time_third"] = thirds_label(emb["Metadata_Time"])
emb["hours_since_first_frame"] = (emb["Metadata_Time"] - 1) * MINUTES_PER_TIMEPOINT / 60
emb.to_csv(results_dir / "embedding_plot_data.csv", index=False)
print(emb.shape, emb["time_third"].unique().tolist())

# ## mAP over time
# Top: mean mAP over the 12 treated conditions (DMSO shown separately as the reproducibility of the negative control).
# Bottom: HCI minus SYTOX, per condition (thin) and mean ± SEM across conditions (thick). The 12 conditions are the
# unit for the mean ± SEM; they are not independent replicates of a single question, since a treatment appears at 2 doses.

# In[2]:

m = pd.read_csv(results_dir / "map_by_condition_time.csv")
m["hours_since_first_frame"] = (m["Metadata_Time"] - 1) * MINUTES_PER_TIMEPOINT / 60
m.to_csv(results_dir / "map_plot_data.csv", index=False)
wide = m.pivot_table(index=["Metadata_Time", "condition", "treatment", "hours_since_first_frame"], columns="feature_set",
                     values="mean_average_precision").reset_index()
wide["hci_minus_sytox"] = wide["hci_all"] - wide["sytox"]
wide = wide.loc[wide.treatment != "DMSO"]
wide.to_csv(results_dir / "map_hci_minus_sytox.csv", index=False)
print(wide.groupby(wide.Metadata_Time <= 96)["hci_minus_sytox"].mean().rename({True: "first third", False: "later"}).round(3).to_string())

# ## A control for the early-time signal
# At the very first frames a drug has had little or no time to change a cell, yet treated conditions already have a high mAP
# and the HCI sets are ahead of SYTOX. DMSO wells are the contrast: they sit in columns 2, 3 and 4, so they are *not* a
# contiguous block. If early mAP is high for treated conditions and low for DMSO, either (i) the drugs act within minutes, or
# (ii) conditions that occupy neighbouring wells look alike for reasons of position, seeding or edge effects. **These two
# explanations cannot be separated with this plate**, so the early HCI advantage cannot be read as earlier biological detection.

# In[3]:

early = m.loc[m.Metadata_Time <= 6].assign(group=lambda d: np.where(d.treatment == "DMSO", "DMSO (not blocked)", "treated (blocked)"))
early_tab = early.groupby(["group", "feature_set"])["mean_average_precision"].mean().unstack("feature_set").round(3)
early_tab.to_csv(results_dir / "map_first_hour.csv")
print("mean mAP over the first 6 frames (first hour, nominal):")
early_tab[["all", "hci_all", "sytox", "hci_shape"]]
