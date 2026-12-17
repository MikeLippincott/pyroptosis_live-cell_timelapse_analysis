#!/usr/bin/env python
# coding: utf-8

# # 2. mAP
# Calculate the mean average precision and save the result.
# 
# **Question.** How reproducibly does a treatment condition look like itself, relative to every other condition?
# 
# **Method.** At each timepoint, for each feature set, `copairs` ranks all other wells by cosine similarity to a query well.
# A **positive** is a different well of the *same condition* (treatment + dose, e.g. `Nigericin+LPS 5 uM`); a **negative** is
# a well of any other condition. Average precision is averaged over the replicate wells of a condition to give its mAP.
# The p-value is a permutation test (1,000 label shuffles), BH-corrected across the 13 conditions at that timepoint.
# 
# **Unit.** The well. Each condition has 3 replicate wells (DMSO has 4), so a condition's mAP rests on 3-6 positive pairs. The
# per-timepoint p-values are therefore coarse, and **adjacent timepoints are not independent**.
# 
# **Feature sets.** `all` (1,205 features), `hci_all` (no SYTOX), `sytox`, `hci_shape` (AreaShape only, the baseline for
# "morphology without any stain intensity").

# In[ ]:


import sys
import time

import numpy as np
import pandas as pd
from copairs.map import average_precision, mean_average_precision
from joblib import Parallel, delayed
from nas_path_package.core import init_notebook

root_dir, in_notebook = init_notebook()
sys.path.insert(0, str(root_dir))
from utils.profiles import apply_window, feature_sets, load_window

module = root_dir / "2.EDA"
results_dir = module / "results"
results_dir.mkdir(exist_ok=True)
interim = root_dir / "data" / "interim"
window = load_window(root_dir)
NULL_SIZE, ALPHA, SEED = 1000, 0.05, 0

cache_files = [results_dir / "map_by_condition_time.parquet", results_dir / "map_by_condition_time.csv"]
USE_CACHE = all(p.is_file() for p in cache_files)
if USE_CACHE:
    print("Using cached mAP results in", results_dir)
else:
    wells = apply_window(pd.read_parquet(interim / "well_level_feature_selected.parquet"), window)
    manifest = pd.read_parquet(interim / "feature_manifest.parquet")
    fsets = feature_sets(manifest)
    sets = {"all": fsets["hci_and_sytox"], "hci_all": fsets["hci_all"], "sytox": fsets["sytox"], "hci_shape": fsets["hci_shape"]}
    print({k: len(v) for k, v in sets.items()}, "| conditions:", wells.condition.nunique())


# In[ ]:


if not USE_CACHE:
    def map_one(timepoint: int, set_name: str) -> pd.DataFrame:
        """mAP per condition for one timepoint and feature set."""
        t = wells.loc[wells.Metadata_Time == timepoint].reset_index(drop=True)
        meta = t[["Metadata_Well", "condition"]]
        ap = average_precision(meta, t[sets[set_name]].to_numpy(dtype=float), pos_sameby=["condition"],
                               pos_diffby=["Metadata_Well"], neg_sameby=[], neg_diffby=["condition"], progress_bar=False)
        m = mean_average_precision(ap, sameby=["condition"], null_size=NULL_SIZE, threshold=ALPHA, seed=SEED,
                                   progress_bar=False, max_workers=1)
        m = m.drop(columns="indices")
        m.insert(0, "Metadata_Time", timepoint)
        m.insert(0, "feature_set", set_name)
        return m

    timepoints = sorted(wells.Metadata_Time.unique())
    t0 = time.time()
    parts = Parallel(n_jobs=24)(delayed(map_one)(t, s) for s in sets for t in timepoints)
    mAP = pd.concat(parts, ignore_index=True)
    print(f"{len(mAP):,} rows in {time.time() - t0:.0f}s")


# In[ ]:


if USE_CACHE:
    mAP = pd.read_parquet(results_dir / "map_by_condition_time.parquet")
    print("loaded cached", mAP.shape)
else:
    n_wells = wells.groupby("condition")["Metadata_Well"].nunique().rename("n_wells")
    mAP = mAP.merge(n_wells, left_on="condition", right_index=True)
    mAP = mAP.merge(wells[["condition", "treatment", "treatment_class", "role"]].drop_duplicates("condition"), on="condition")
    assert mAP.groupby(["feature_set", "Metadata_Time"]).size().eq(13).all()
    mAP.to_parquet(results_dir / "map_by_condition_time.parquet", index=False)
    mAP.to_csv(results_dir / "map_by_condition_time.csv", index=False)
    print("saved", mAP.shape)
mAP.groupby("feature_set")[["mean_average_precision", "mean_normalized_average_precision"]].mean().round(3)


# `mean_average_precision` is the raw value; `mean_normalized_average_precision` rescales so that 0 is chance for that
# condition's pair counts, which makes conditions with different numbers of wells comparable.

# In[ ]:


treated = mAP.loc[mAP.treatment != "DMSO"]
share = (treated.groupby(["feature_set", "Metadata_Time"])["below_corrected_p"].mean().groupby("feature_set").mean().round(3))
print("average share of the 12 treated conditions with BH-corrected p < 0.05 per timepoint:\n", share.to_string())

