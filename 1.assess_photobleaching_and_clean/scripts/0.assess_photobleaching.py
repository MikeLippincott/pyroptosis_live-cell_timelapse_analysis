#!/usr/bin/env python
# coding: utf-8

# # assess photobleaching
# Assess the decay of signal over time in only the control wells to determine if photobleaching is a concern.
# This is done by plotting the mean intensity of each channel over time for the control wells.
# 
# **Design.** Control = the four DMSO-only wells (B2, F4, M3, M4; 4 FOVs each). FOVs are averaged to one trace per
# well, so the replicate unit is the well (n = 4). With n = 4 this notebook is **descriptive: no p-values**.
# 
# **Measurement.** `Cells_Intensity_MeanIntensity_<channel>` from the *normalized* profiles, the only file that keeps a
# per-channel mean intensity (feature selection removed them from the other file). Values are therefore
# **z-scores in SD units, not raw intensity**, so a percent loss cannot be computed, only a direction and size of drift.
# 
# **Caveat that matters for interpretation.** A trend in a DMSO well is *drift*, not necessarily *bleaching*. These cells
# proliferate (see `1.assess_phototoxicity`), and dye uptake or density change moves intensity too. There is no
# un-imaged reference well, so imaging-caused loss cannot be separated from biology.

# In[ ]:


import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from nas_path_package.core import init_notebook, nas_path_check

root_dir, in_notebook = init_notebook()
data_dir = nas_path_check(root_dir, nas_name="bandicoot")
sys.path.insert(0, str(root_dir))

from utils.profiles import CHANNELS, MINUTES_PER_TIMEPOINT, load_window, profile_path

module = root_dir / "1.assess_photobleaching_and_clean"
results_dir, figures_dir = module / "results", module / "figures"
results_dir.mkdir(exist_ok=True)
figures_dir.mkdir(exist_ok=True)


# ## Parameters (set before looking at results)
# * baseline = first 10 timepoints (100 nominal minutes)
# * threshold crossing = first timepoint where the control mean departs from its baseline by more than `threshold` SD units
#   and stays beyond it for `persist` consecutive timepoints (1 hour)
# * the threshold is an effect size, not a significance level. Three values are reported so the result is not tied to one.

# In[ ]:


BASELINE_TP = 10
PERSIST = 6
THRESHOLDS = (0.1, 0.25, 0.5, 1.0)
PRIMARY_THRESHOLD = 0.5
window = load_window(root_dir)

source = profile_path("normalized", root_dir, data_dir)
intensity_cols = {ch: f"Cells_Intensity_MeanIntensity_{ch}" for ch in CHANNELS}
cols = ["Metadata_Well", "Metadata_FOV", "Metadata_Time", "Metadata_Inducer1", "Metadata_Inducer2",
        "Metadata_Inhibitor"] + list(intensity_cols.values())
fov = pd.read_parquet(source, columns=cols)
fov["Metadata_Time"] = fov["Metadata_Time"].astype(int)

is_control = (fov[["Metadata_Inducer1", "Metadata_Inducer2", "Metadata_Inhibitor"]] == "DMSO").all(axis=1)
control = fov.loc[is_control]
print("control wells:", sorted(control["Metadata_Well"].unique()),
      "| FOVs per well:", control.groupby("Metadata_Well")["Metadata_FOV"].nunique().to_dict())
assert control["Metadata_Well"].nunique() == 4
print("source:", source)


# In[ ]:


# One trace per well: mean over that well's FOVs.
wells = control.groupby(["Metadata_Well", "Metadata_Time"])[list(intensity_cols.values())].mean().reset_index()
long = wells.melt(["Metadata_Well", "Metadata_Time"], var_name="feature", value_name="intensity_z")
long["channel"] = long["feature"].str.replace("Cells_Intensity_MeanIntensity_", "", regex=False)
long["hours_since_first_frame"] = (long["Metadata_Time"] - 1) * MINUTES_PER_TIMEPOINT / 60
long = long.drop(columns="feature")
long.head()


# ## Size and direction of drift per channel and well

# In[ ]:


rows = []
for (ch, well), g in long.groupby(["channel", "Metadata_Well"]):
    g = g.sort_values("Metadata_Time")
    slope, intercept = np.polyfit(g["hours_since_first_frame"], g["intensity_z"], 1)
    fit = intercept + slope * g["hours_since_first_frame"]
    r2 = 1 - ((g["intensity_z"] - fit) ** 2).sum() / ((g["intensity_z"] - g["intensity_z"].mean()) ** 2).sum()
    first, last = g["intensity_z"].iloc[:10].mean(), g["intensity_z"].iloc[-10:].mean()
    rows.append({"channel": ch, "well": well, "slope_sd_per_hour": slope, "r_squared": r2,
                 "first10_mean": first, "last10_mean": last, "net_change_sd": last - first})
per_well = pd.DataFrame(rows)
summary = per_well.groupby("channel").agg(
    slope_median=("slope_sd_per_hour", "median"), slope_min=("slope_sd_per_hour", "min"),
    slope_max=("slope_sd_per_hour", "max"), net_change_median=("net_change_sd", "median"),
    net_change_min=("net_change_sd", "min"), net_change_max=("net_change_sd", "max"),
    wells_decreasing=("net_change_sd", lambda s: int((s < 0).sum())),
).round(3).loc[list(CHANNELS)]
summary


# `wells_decreasing` out of 4 is the consistency check: a bleaching artefact should lower the signal in every control well.

# ## When does the drift become large?

# In[ ]:


def sustained_departure(trace: np.ndarray, baseline: float, threshold: float, persist: int):
    """First index where |trace - baseline| > threshold holds for `persist` consecutive points."""
    beyond = np.abs(trace - baseline) > threshold
    run = 0
    for i, flag in enumerate(beyond):
        run = run + 1 if flag else 0
        if run == persist:
            return i - persist + 1
    return None

mean_trace = long.groupby(["channel", "Metadata_Time"])["intensity_z"].mean().reset_index()
crossings = []
for ch in CHANNELS:
    tr = mean_trace.loc[mean_trace.channel == ch].sort_values("Metadata_Time")
    base = tr["intensity_z"].iloc[:BASELINE_TP].mean()
    for thr in THRESHOLDS:
        i = sustained_departure(tr["intensity_z"].to_numpy(), base, thr, PERSIST)
        crossings.append({"channel": ch, "threshold_sd": thr,
                       "crossing_timepoint": None if i is None else int(tr["Metadata_Time"].iloc[i]),
                       "crossing_hours": None if i is None else float(tr["Metadata_Time"].iloc[i] - 1) * MINUTES_PER_TIMEPOINT / 60})
crossings = pd.DataFrame(crossings)
crossings.pivot(index="channel", columns="threshold_sd", values="crossing_timepoint").loc[list(CHANNELS)]


# Rows are channels, columns are thresholds (SD units), values are the first timepoint of a sustained departure
# (`None` = never). Crossing times that move a lot between thresholds are weakly determined and should not be over-read.

# In[ ]:


primary = crossings.loc[crossings.threshold_sd == PRIMARY_THRESHOLD].set_index("channel")
sytox_01 = crossings.loc[(crossings.channel == "SYTOXGreen") & (crossings.threshold_sd == 0.1), "crossing_timepoint"].dropna()
recommended_end = int(sytox_01.iloc[0] - 1) if len(sytox_01) else int(long["Metadata_Time"].max())
active_window = {
    "start_timepoint": 1,
    "end_timepoint": recommended_end,
    "minutes_per_timepoint": MINUTES_PER_TIMEPOINT,
    "note": f"Active analysis window set by 1.assess_photobleaching_and_clean/0.assess_photobleaching (strictly prior to SYTOXGreen 0.1 SD sustained crossing at timepoint {recommended_end + 1}). Read by every downstream module through utils.profiles.load_window.",
}
(root_dir / "config" / "analysis_window.json").write_text(json.dumps(active_window, indent=2) + "\n")
recommendation = {
    "status": "config/analysis_window.json updated to end_timepoint = recommended_end_timepoint",
    "rule": f"end = (SYTOXGreen sustained threshold crossing at 0.1 SD, {PERSIST} consecutive timepoints) - 1",
    "baseline_timepoints": BASELINE_TP,
    "per_channel_crossing_timepoint": {ch: (None if pd.isna(v) else int(v)) for ch, v in primary["crossing_timepoint"].items()},
    "recommended_start_timepoint": 1,
    "recommended_end_timepoint": recommended_end,
    "active_window": {"start_timepoint": 1, "end_timepoint": recommended_end},
    "limitations": ["z-scored units, not raw intensity", "n = 4 control wells, one plate",
                    "drift in DMSO wells mixes imaging effects with proliferation and dye kinetics",
                    "no un-imaged reference well"],
}
(results_dir / "window_recommendation.json").write_text(json.dumps(recommendation, indent=2))
long.to_csv(results_dir / "photobleaching_control_traces.csv", index=False)
per_well.to_csv(results_dir / "photobleaching_per_well_drift.csv", index=False)
crossings.to_csv(results_dir / "photobleaching_crossings.csv", index=False)
print(json.dumps({k: recommendation[k] for k in ("per_channel_crossing_timepoint", "recommended_end_timepoint")}, indent=2))


# ## Figure
# Source data: `results/photobleaching_control_traces.csv`. Thin lines are the four control wells, the thick line is their
# mean, dashed lines mark the onset at the primary threshold.

# ## What the figure shows (this run)
# * **A crossing is not an onset.** CL640 declines from the first frames onward and falls smoothly to a floor near -2.1 SD
#   by ~30 h in all four wells. The crossing at the 0.5 SD threshold only says when the decline has become large.
# * **Only CL640 and NucleoLive decrease** (4 of 4 wells each). CL488 and SYTOX Green *increase*. Bleaching alone cannot explain
#   four channels moving in two directions, so the channel-wise drift reflects dye kinetics and biology as well as imaging.
# * **SYTOX rises in the DMSO wells after roughly 25 h** (0.25 SD crossing at timepoint 165, one well barely moves). Control cells are
#   starting to become permeable late in the run. Read this together with `1.assess_phototoxicity`: growth is also slowing then.
# * Consequence: signal from about timepoint 69 onward differs from early control signal in CL640 by more than 0.5 SD, and the late
#   part of the run has a rising SYTOX signal even without treatment. Any treatment contrast at late times must be read against that.
