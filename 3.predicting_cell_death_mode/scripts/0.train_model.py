#!/usr/bin/env python
# coding: utf-8

# This module trains an elastic net model to determine if a well's profile is:
# - Apoptotic
# - Pyroptotic
# - Control
# 
# By comparing the use of HCI (ChromaLive) against the use of single-marker live-dead assay like SYTOX.
# 
# The null hypothesis is that there is no difference between the use of HCI (ChromaLive) and single-marker live-dead assays like SYTOX in determining the cell death mode of a well's profile.
# 
# I have a few questions that I want to answer here:
# 1. Is there a significant difference between the use of HCI (ChromaLive) and single-marker live-dead assays like SYTOX in determining the cell death mode of a well's profile?
#     a. using image-based profiles for both HCI (ChromaLive) and single-marker live-dead assays like SYTOX features of the nucleus essentially
#     b. using image-based profiles for HCI (ChromaLive) and single-marker live-dead assays like SYTOX features of just intensity (presence/absence)
#     c. using HCI Nuclear stains (NucleoLive) vs single-marker live-dead assays like SYTOX (both profiles)
#     d. using HCI Nuclear stains (NucleoLive) vs single-marker live-dead assays like SYTOX (just intensity)
# 2. What does each method reveal about the cell death mode of a well's profile?
#     a. can we pull out information about specific cell death modes from each method listed above (a, b, c, d)?
# 3. Does HCI or live-dead give a quicker or more accurate determination of the cell death mode of a well's profile? Which is more reliable?

# ## Design (fixed before looking at results)
# * **Task.** Three classes at the well level: apoptosis (Staurosporine, 6 wells), pyroptosis (Nigericin+LPS, 6 wells), control (DMSO, 4 wells). One model per feature set per timepoint, so a
#   timepoint-by-timepoint accuracy curve results. Other treatments are not used here.
# * **Model.** Median impute -> standardize -> elastic-net multinomial logistic regression (`utils/modeling.make_model`, C = 1, l1_ratio = 0.5, balanced class weights).
# * **Validation.** Whole wells are held out (3 folds, 10 repeats, stratified by class). The *same* fold assignments are used for every feature set and timepoint, so methods are compared on identical splits.
#   Fitting (imputation, scaling, penalty) uses training wells only.
# * **Feature sets** (Nuclei compartment only; the manifest's `channel` says which stain a feature comes from):
# 
#   | Set | Contents | Question |
#   |---|---|---|
#   | `hci_nuclei` | all Nuclei features of CL488, CL640 and NucleoLive + Nuclei AreaShape | 1a |
#   | `sytox_nuclei` | all Nuclei features of SYTOX Green + Nuclei AreaShape | 1a, 1c |
#   | `hci_intensity` | Nuclei **Intensity**-category features of CL488, CL640, NucleoLive | 1b |
#   | `sytox_intensity` | Nuclei Intensity-category features of SYTOX Green | 1b, 1d |
#   | `nucleolive_nuclei` | all Nuclei features of NucleoLive + Nuclei AreaShape | 1c |
#   | `nucleolive_intensity` | Nuclei Intensity-category features of NucleoLive | 1d |
# 
#   Nuclei AreaShape is identical in every `*_nuclei` set, so it cannot explain a difference between methods. The HCI sets contain three stains and SYTOX one, so HCI also has more features;
#   `nucleolive_*` vs `sytox_*` (1c, 1d) is the one-stain-against-one-stain comparison.
# * **Reference models.** A model using only the well's plate position (row and column) shows what position alone gives. At the first timepoint drugs cannot have acted, so any accuracy above chance there is position, density or staining offset and not a death mode.
# * **Chance** for a three-class balanced accuracy is 1/3.

# In[ ]:


import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from nas_path_package.core import init_notebook, nas_path_check

root_dir, in_notebook = init_notebook()
data_dir = nas_path_check(root_dir, nas_name="bandicoot")
sys.path.insert(0, str(root_dir))
from utils.modeling import balanced_accuracy_from_correct, cv_well_scores, fold_matrix, load_wells
from utils.profiles import apply_window, load_window

module = root_dir / "3.predicting_cell_death_mode"
results_dir = module / "results"
results_dir.mkdir(exist_ok=True)
_CACHE = ['feature_sets.csv', 'well_design.csv', 'reference_position_models.csv', 'well_predictions.parquet', 'balanced_accuracy_over_time.csv']
if all((results_dir / f).is_file() for f in _CACHE):
    print('Using cached 0.train_model results in', results_dir)
    sys.exit(0)
window = load_window(root_dir)
w = apply_window(load_wells(root_dir), window)
man = pd.read_parquet(root_dir / "data/interim/feature_manifest.parquet")
man = man.loc[~man.id_like & ~man.non_finite & man.feature.isin(w.columns)]
meta = pd.read_parquet(root_dir / "data/interim/well_metadata.parquet")
print("analysis window:", window)


# ## Feature sets

# In[ ]:


HCI_CHANNELS = ["CL488", "CL640", "NucleoLive"]
def pick(channels, intensity_only, compartment="Nuclei"):
    sub = man.loc[man.compartment == compartment]
    if intensity_only:
        sel = sub.loc[sub.channel.isin(channels) & (sub.category == "Intensity")]
    else:
        sel = sub.loc[sub.channel.isin(channels) | (sub.category == "AreaShape")]
    return sel.feature.tolist()

SETS = {
    "hci_nuclei": pick(HCI_CHANNELS, False), "sytox_nuclei": pick(["SYTOXGreen"], False),
    "hci_cells": pick(HCI_CHANNELS, False, "Cells"), "sytox_cells": pick(["SYTOXGreen"], False, "Cells"),
    "hci_intensity": pick(HCI_CHANNELS, True), "sytox_intensity": pick(["SYTOXGreen"], True),
    "nucleolive_nuclei": pick(["NucleoLive"], False), "nucleolive_intensity": pick(["NucleoLive"], True),
}
COMPARISONS = {"1a nuclei profile: HCI vs SYTOX": ("hci_nuclei", "sytox_nuclei"),
               "1b intensity only: HCI vs SYTOX": ("hci_intensity", "sytox_intensity"),
               "1c nuclei profile: NucleoLive vs SYTOX": ("nucleolive_nuclei", "sytox_nuclei"),
               "1d intensity only: NucleoLive vs SYTOX": ("nucleolive_intensity", "sytox_intensity")}
assert all(f in w.columns for fs in SETS.values() for f in fs)
membership = pd.DataFrame([(s, f) for s, fs in SETS.items() for f in fs], columns=["feature_set", "feature"]).merge(man, on="feature")
membership.to_csv(results_dir / "feature_sets.csv", index=False)
pd.Series({s: len(f) for s, f in SETS.items()}, name="n_features").to_frame()


# ## Wells, labels, and the plate positions of the three classes

# In[ ]:


TRI = ["apoptosis", "control", "pyroptosis"]
d = w.loc[w.role.eq("primary") & w.treatment_class.isin(TRI)]
wells = sorted(d.Metadata_Well.unique())
design = meta.set_index("Metadata_Well").loc[wells, ["treatment_class", "treatment", "condition", "dose", "dose_unit", "plate_row", "plate_col"]].reset_index()
design.to_csv(results_dir / "well_design.csv", index=False)
y = design.treatment_class.map({c: i for i, c in enumerate(TRI)}).to_numpy()
folds = fold_matrix(pd.Series(y, index=wells)).to_numpy()          # (10 repeats, 28 wells)
assert d.groupby("Metadata_Time").Metadata_Well.nunique().eq(len(wells)).all(), "a well is missing at some timepoint"
print(design.groupby(["treatment_class", "plate_col"]).size().unstack(fill_value=0))
print("wells per class:", dict(zip(TRI, np.bincount(y))))


# ## Reference models that use position only

# In[ ]:


pos = design[["plate_row", "plate_col"]].to_numpy(float)
refs = []
for name, X in (("position (row + column)", pos), ("plate column only", pos[:, [1]]), ("plate row only", pos[:, [0]])):
    c, _, _ = cv_well_scores(X, y, folds, 3)
    refs.append({"model": name, "balanced_accuracy": balanced_accuracy_from_correct(c, y)})
refs = pd.DataFrame(refs)
refs.to_csv(results_dir / "reference_position_models.csv", index=False)
refs


# ## Train every feature set at every timepoint (whole-well hold-out, 3 folds x 10 repeats)
# For each well the notebook stores the fraction of repeats in which it was classified correctly and its mean out-of-fold probability for each class.

# In[ ]:


times = sorted(d.Metadata_Time.unique())
by_time = {t: g.sort_values("Metadata_Well").set_index("Metadata_Well").loc[wells] for t, g in d.groupby("Metadata_Time")}
jobs = [(s, t) for s in SETS for t in times]

def task(X):
    warnings.simplefilter("ignore")
    return cv_well_scores(X, y, folds, 3)

out = Parallel(n_jobs=30, batch_size=4)(delayed(task)(by_time[t][SETS[s]].to_numpy(float)) for s, t in jobs)
rows = []
for (s, t), (c, p, bad) in zip(jobs, out):
    rows.append(pd.DataFrame({"feature_set": s, "time": t, "well": wells, "true": [TRI[i] for i in y], "frac_correct": c,
                              **{f"p_{k}": p[:, i] for i, k in enumerate(TRI)}, "n_nonconverged_fits": bad}))
pred = pd.concat(rows, ignore_index=True)
pred.to_parquet(results_dir / "well_predictions.parquet")
print(f"{len(pred):,} well x timepoint x set rows; non-converged fits: {pred.groupby(['feature_set','time']).n_nonconverged_fits.first().sum():,} of {len(jobs) * folds.size:,}")


# ## Balanced accuracy by feature set and part of the run

# In[ ]:


ba = pred.groupby(["feature_set", "time", "true"]).frac_correct.mean().groupby(["feature_set", "time"]).mean().rename("balanced_accuracy").reset_index()
ba.to_csv(results_dir / "balanced_accuracy_over_time.csv", index=False)
ba["part"] = pd.cut(ba.time, [0, 36, 96, 192, 288], labels=["0-6 h", "6-16 h", "16-32 h", "32-48 h"])
print("t = 1 (before drugs can act):"); print(ba.loc[ba.time == 1].set_index("feature_set").balanced_accuracy.round(2).to_dict())
ba.groupby(["feature_set", "part"], observed=True).balanced_accuracy.mean().unstack("part").round(2)


# ## Reading these results
# * **Every feature set is above chance by 6-16 h, and the nuclear profiles reach 0.90-0.94 by the last window.** Balanced accuracy (chance 0.33) by window 0-6 / 6-16 / 16-32 / 32-48 h: HCI nuclei 0.68 / 0.90 / 0.96 / 0.94; SYTOX nuclei 0.60 / 0.73 / 0.88 / 0.90; HCI intensity 0.71 / 0.80 / 0.86 / 0.86; SYTOX intensity 0.44 / 0.46 / 0.69 / 0.82; NucleoLive nuclei 0.66 / 0.88 / 0.80 / 0.91; NucleoLive intensity 0.55 / 0.67 / 0.62 / 0.67.
# * **The HCI sets already classify at the first timepoint, before drugs can act.** At t = 1 HCI nuclei score 0.73 and HCI intensity 0.76, against 0.45 and 0.48 for the SYTOX sets and 0.69 for plate column alone. That level is a well offset (position, density, staining), not a death mode, and the early HCI "lead" in notebooks 1-2 sits on top of it. The gain over the t = 1 level is the fair measure of response; notebook 1 estimates it as the baseline `b` of the fitted curve.
# * **SYTOX intensity (5 features) is the slowest**: not distinguishable from chance by label permutation until about 32 h (0.69 over 16-32 h) and above 0.8 only in the last window. This is the expected behaviour of a late live/dead dye.
# * **Not a clean stain-vs-stain comparison for the nuclei-profile sets.** `*_nuclei` sets include 48 Nuclei AreaShape features that are identical in the HCI and SYTOX sets, and notebook 3 shows shape carries 56-77% of the SYTOX nuclei-profile weight. The intensity-only sets (1b, 1d) separate the stains cleanly.
# * **Feature counts differ** (HCI nuclei 317, SYTOX nuclei 135, NucleoLive nuclei 135; HCI intensity 24, NucleoLive intensity 9, SYTOX intensity 5), so HCI vs SYTOX also compares feature-space size; the NucleoLive-vs-SYTOX pairs (1c, 1d) have matching channel counts.
# * **Caveats.** 28 wells on one plate; each treated class occupies one plate column and plate column alone gives 0.69, so a well-level offset can be learned as a class; upstream feature selection used the whole plate; time is nominal.
