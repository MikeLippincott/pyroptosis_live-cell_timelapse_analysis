#!/usr/bin/env python
# coding: utf-8

# # assess_phototoxicity
# Assess the toxicity of the imaging conditions by plotting the number of cells over time in only the control wells.
# 
# **Design.** Control = the four DMSO-only wells. The cell number of a well is the sum of the segmented cells
# (`Metadata_single_cell_count`) over its FOVs, so the unit is the well (n = 4) and this is **descriptive, no p-values**.
# 
# **What can and cannot be concluded.** Repeated imaging that damages cells would show as growth that slows, stalls or
# reverses. These are proliferating suspension cells, so the expected healthy trace *rises*. Two limits apply:
# 1. there is no un-imaged (or less-imaged) reference well, so a slow-growth result cannot be attributed to light;
# 2. the count is cells **segmented inside the imaged FOVs**. Cells moving in or out, and merged objects at high density,
#    change it independently of viability, and crowding can produce a plateau that is not toxicity.
# A rising trace is therefore reassuring but not proof of the absence of phototoxicity.

# In[1]:


import json
import sys

import numpy as np
import pandas as pd
from IPython.display import Image, display
from nas_path_package.core import init_notebook, nas_path_check

root_dir, in_notebook = init_notebook()
data_dir = nas_path_check(root_dir, nas_name="bandicoot")
sys.path.insert(0, str(root_dir))

from utils.profiles import MINUTES_PER_TIMEPOINT, profile_path, run_r

module = root_dir / "1.assess_photobleaching_and_clean"
results_dir, figures_dir = module / "results", module / "figures"
results_dir.mkdir(exist_ok=True)
figures_dir.mkdir(exist_ok=True)


# In[2]:


source = profile_path("feature_selected", root_dir, data_dir)
cols = ["Metadata_Well", "Metadata_FOV", "Metadata_Time", "Metadata_Inducer1", "Metadata_Inducer2",
        "Metadata_Inhibitor", "Metadata_single_cell_count"]
fov = pd.read_parquet(source, columns=cols)
fov["Metadata_Time"] = fov["Metadata_Time"].astype(int)
is_control = (fov[["Metadata_Inducer1", "Metadata_Inducer2", "Metadata_Inhibitor"]] == "DMSO").all(axis=1)
control = fov.loc[is_control]
assert control["Metadata_Well"].nunique() == 4
print("control wells:", sorted(control["Metadata_Well"].unique()), "| source:", source.name)

counts = (control.groupby(["Metadata_Well", "Metadata_Time"])
          .agg(n_cells=("Metadata_single_cell_count", "sum"), n_fov=("Metadata_FOV", "nunique")).reset_index())
assert (counts["n_fov"] == 4).all(), "a control well is missing a FOV"
counts["hours_since_first_frame"] = (counts["Metadata_Time"] - 1) * MINUTES_PER_TIMEPOINT / 60
baseline = counts[counts["Metadata_Time"] <= 10].groupby("Metadata_Well")["n_cells"].mean().rename("baseline_cells")
counts = counts.merge(baseline, on="Metadata_Well")
counts["log2_fold_change"] = np.log2(counts["n_cells"] / counts["baseline_cells"])
counts.groupby("Metadata_Time")["n_cells"].agg(["mean", "min", "max"]).iloc[[0, 49, 99, 149, 199, 249, 287]].round(0)


# ## Growth behaviour per control well
# * **apparent doubling time** from the log-linear slope over the first 24 h (timepoints 1-144)
# * **local growth rate** in non-overlapping 6 h blocks (36 timepoints); a *negative* block is a decline
# * **peak** of a 1 h running mean and the change from peak to the last hour

# In[3]:


rows = []
for well, g in counts.groupby("Metadata_Well"):
    g = g.sort_values("Metadata_Time")
    y = np.log2(g["n_cells"].to_numpy(dtype=float))
    h = g["hours_since_first_frame"].to_numpy()
    early = g["Metadata_Time"] <= 144
    slope24 = np.polyfit(h[early], y[early], 1)[0]
    block = []
    for start in range(0, len(g) - 35, 36):
        sl = slice(start, start + 36)
        block.append(float(np.polyfit(h[sl], y[sl], 1)[0]))
    smooth = pd.Series(g["n_cells"].to_numpy(dtype=float)).rolling(6, center=True, min_periods=1).mean().to_numpy()
    rows.append({
        "well": well, "cells_first10_mean": g["n_cells"].iloc[:10].mean(), "cells_last10_mean": g["n_cells"].iloc[-10:].mean(),
        "fold_change_end_vs_start": g["n_cells"].iloc[-10:].mean() / g["n_cells"].iloc[:10].mean(),
        "doubling_time_first24h_h": (1 / slope24) if slope24 > 0 else np.nan,
        "blocks_total": len(block), "blocks_declining": int(sum(b < 0 for b in block)),
        "growth_rate_log2_per_h_by_block": [round(b, 4) for b in block],
        "peak_timepoint": int(g["Metadata_Time"].to_numpy()[int(np.argmax(smooth))]),
        "peak_to_end_change_pct": 100 * (smooth[-1] / smooth.max() - 1),
    })
per_well = pd.DataFrame(rows)
per_well.drop(columns="growth_rate_log2_per_h_by_block").round(3)


# In[4]:


print("log2 growth rate per hour, by 6 h block, per well (negative = declining):")
for _, r in per_well.iterrows():
    print(f"  {r['well']}:", r["growth_rate_log2_per_h_by_block"])


# Growth rate should fall as the wells fill (crowding), so a declining late block is expected from density alone.
# What would point to toxicity is an **early** decline or stall, or wells that diverge from each other. Look at the early blocks first.

# In[5]:


out = {
    "n_control_wells": 4,
    "median_fold_change_end_vs_start": float(per_well["fold_change_end_vs_start"].median()),
    "fold_change_range": [float(per_well["fold_change_end_vs_start"].min()), float(per_well["fold_change_end_vs_start"].max())],
    "median_doubling_time_first24h_hours": float(per_well["doubling_time_first24h_h"].median()),
    "wells_with_any_declining_block": int((per_well["blocks_declining"] > 0).sum()),
    "interpretation_limits": ["no un-imaged reference", "segmented-in-FOV count, not total well count",
                              "crowding can mimic a plateau", "n = 4 wells, one plate"],
}
(results_dir / "phototoxicity_summary.json").write_text(json.dumps(out, indent=2))
counts.to_csv(results_dir / "phototoxicity_control_cell_counts.csv", index=False)
per_well.drop(columns="growth_rate_log2_per_h_by_block").to_csv(results_dir / "phototoxicity_per_well.csv", index=False)
print(json.dumps(out, indent=2))


# ## Figure
# Source data: `results/phototoxicity_control_cell_counts.csv`. Left: segmented cells per well. Right: log2 fold change
# against each well's own first-10-timepoint mean, so wells that started at different densities are comparable.

# ## SYTOX Green in the control wells: a direct cytotoxicity readout
# SYTOX Green only enters cells whose plasma membrane has lost integrity, so a rising SYTOX signal in **untreated (DMSO)**
# wells is the direct evidence of cell death in the absence of any drug. Cell number (above) shows growth; SYTOX shows loss of
# viability, and the two can disagree.
# 
# Measured here as the per-well mean of `Cells_` and `Nuclei_Intensity_MeanIntensity_SYTOXGreen` (z-score, SD units, from the
# normalized profiles; the feature-selected file does not keep them). Baseline = first 10 timepoints. A *rise* = the well mean
# exceeds its baseline by more than a threshold for 6 consecutive timepoints (thresholds fixed in advance, three shown).
# The signal is an average over all cells in the well, so it is a population shift in permeability, not a count of dead cells.

# In[6]:


sytox_cols = {c: f"{c}_Intensity_MeanIntensity_SYTOXGreen" for c in ("Cells", "Nuclei")}
norm = pd.read_parquet(profile_path("normalized", root_dir, data_dir),
                       columns=["Metadata_Well", "Metadata_Time", "Metadata_Inducer1", "Metadata_Inducer2", "Metadata_Inhibitor"]
                       + list(sytox_cols.values()))
norm["Metadata_Time"] = norm["Metadata_Time"].astype(int)
norm = norm.loc[(norm[["Metadata_Inducer1", "Metadata_Inducer2", "Metadata_Inhibitor"]] == "DMSO").all(axis=1)]
assert norm["Metadata_Well"].nunique() == 4
sy = norm.groupby(["Metadata_Well", "Metadata_Time"])[list(sytox_cols.values())].mean().reset_index()
sy = sy.melt(["Metadata_Well", "Metadata_Time"], var_name="feature", value_name="sytox_z")
sy["compartment"] = sy["feature"].str.split("_").str[0]
sy["hours_since_first_frame"] = (sy["Metadata_Time"] - 1) * MINUTES_PER_TIMEPOINT / 60
sy = sy.drop(columns="feature")
sy["rise_over_baseline_sd"] = sy["sytox_z"] - sy.groupby(["Metadata_Well", "compartment"])["sytox_z"].transform(
    lambda s: s.sort_index().iloc[:10].mean())
sy.to_csv(results_dir / "cytotoxicity_control_sytox.csv", index=False)


# In[7]:


def first_sustained(flags, persist=6):
    run = 0
    for i, f in enumerate(flags):
        run = run + 1 if f else 0
        if run == persist:
            return i - persist + 1
    return None

rows = []
for (comp, well), g in sy.sort_values("Metadata_Time").groupby(["compartment", "Metadata_Well"]):
    row = {"compartment": comp, "well": well, "end_rise_sd": g["rise_over_baseline_sd"].iloc[-10:].mean(),
           "peak_rise_sd": g["rise_over_baseline_sd"].max()}
    for thr in (0.25, 0.5, 1.0):
        i = first_sustained((g["rise_over_baseline_sd"] > thr).to_numpy())
        row[f"hours_to_rise_gt_{thr}"] = None if i is None else round(float(g["hours_since_first_frame"].iloc[i]), 1)
    rows.append(row)
sytox_summary = pd.DataFrame(rows).round(2)
sytox_summary.to_csv(results_dir / "cytotoxicity_control_sytox_summary.csv", index=False)
sytox_summary


# Hours are nominal hours since the first frame. A blank means the well never stayed above that threshold for 1 hour.

# In[8]:


cells_per_well = counts.set_index(["Metadata_Well", "Metadata_Time"])["n_cells"]
joined = sy.loc[sy.compartment == "Cells"].set_index(["Metadata_Well", "Metadata_Time"]).join(cells_per_well)
print("Spearman correlation between a well's SYTOX rise and its cell number over time (n = 288 timepoints per well; "
      "timepoints are autocorrelated, so descriptive):")
print(joined.groupby("Metadata_Well").apply(lambda g: g["rise_over_baseline_sd"].corr(g["n_cells"], method="spearman")).round(2).to_string())


# ## What the figure shows (this run)
# * **No early decline or stall.** Every control well grows from the first frame; only one well (B2) has a single declining
#   6 h block, and it is the last one.
# * **Growth slows after about 20-25 h** in all wells (curves bend towards a plateau at roughly 2,300-2,700 cells per well).
#   That is consistent with crowding, and it is the same period in which SYTOX starts to rise in these wells
#   (`0.assess_photobleaching`).
# * **Seeding differs between wells.** M3 starts at roughly half the cells of the others (about 800 vs 1,400-1,600), and catches up.
#   Fold change is therefore reported against each well's own baseline. Apparent doubling times of 26-47 h are slow for AML cells;
#   they are the *segmented-in-FOV* count, so they do not estimate the real doubling time.
# * Reassuring but not conclusive: with no un-imaged reference well, steady growth cannot rule out a mild imaging cost.

# ## What the SYTOX trace in untreated wells shows (this run)
# * **SYTOX rises in untreated wells after ~20-25 h in 3 of 4 wells.** Rises over baseline stay above 0.5 SD for 1 h at 26-38 h
#   (cells compartment, B2, M3, M4); F4 never exceeds 0.5 SD (peak 0.54). So the cultures do lose membrane integrity without drug,
#   and this is the cytotoxicity (or simple overgrowth/nutrient exhaustion) baseline against which treated wells must be read.
# * **Wells differ by a lot:** B2 starts rising at ~24 h and plateaus near +2.3 SD by ~40 h, M3 and M4 reach about +1 SD by 48 h, F4 stays almost flat (peak +0.54 SD). Replicate controls are not
#   interchangeable, which is why the module 1 window recommendation is descriptive only.
# * **Cell number and SYTOX move together** (Spearman 0.93-0.99 per well), which is unsurprising because both increase
#   monotonically with time. It does **not** show that dying cells drive the count; it only means that neither can be used to
#   separate time effects from each other here.
# * **Cannot be separated with these data:** whether the SYTOX rise is phototoxicity (imaging light), crowding/nutrient
#   exhaustion, or a handling effect. That needs an unimaged control well, which this plate does not have. What can be said is
#   that **before ~20 h the controls show no SYTOX signal**, so any treated-well SYTOX rise before then is not control-level death.
# * **Consequence for the analysis:** SYTOX as a label of treatment-induced death is only clean in the early part of the run.
#   After ~25 h control wells carry SYTOX signal too, so a late SYTOX signal cannot be attributed to the drug alone.
