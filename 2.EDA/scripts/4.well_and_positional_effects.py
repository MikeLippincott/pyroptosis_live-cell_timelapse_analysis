#!/usr/bin/env python
# coding: utf-8

# # 4. well and positional effects
# Use the PCs to test for well and positional effects, and plot the results.
# 
# **Why this matters here.** Treatments were not randomized over the plate: whole conditions occupy blocks of columns.
# Any plate-position effect (edge evaporation, temperature, illumination, focus) is then indistinguishable from a treatment
# effect. This notebook (a) shows the layout, (b) measures how much of each PC is explained by row and column *beyond*
# treatment, and (c) measures how large well-to-well variation is among replicate wells.
# 
# **Unit.** The well (n = 40). Each well's PC score is averaged over a block of 10 timepoints to give one value per well, so the
# regressions have 40 observations and are not inflated by repeated timepoints.
# 
# **Tests.** For each PC and time block: `PC ~ condition` versus `PC ~ condition + row + column` (F-test, 2 df). Position is
# estimated only from wells that share a condition but sit at different places, so conditions confined to one column or one
# row contribute nothing to it. P-values are Benjamini-Hochberg corrected across all PC × block tests.
# 
# **Well effect ratio.** SD of well means among replicate wells of a condition divided by the SD across the 10 timepoints inside
# a well. Above 1 means replicate wells differ from each other by more than a well fluctuates over an hour and a half.

# In[ ]:


import sys

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from nas_path_package.core import init_notebook
from scipy import stats
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multitest import multipletests

root_dir, in_notebook = init_notebook()
sys.path.insert(0, str(root_dir))
from utils.profiles import load_window

module = root_dir / "2.EDA"
results_dir, figures_dir = module / "results", module / "figures"
results_dir.mkdir(exist_ok=True)
figures_dir.mkdir(exist_ok=True)
window = load_window(root_dir)
pcs = pd.read_parquet(results_dir / "pca_scores.parquet")
N_PC, BLOCK = 10, 10
first, last = window["start_timepoint"], window["end_timepoint"]
mid = (first + last) // 2
blocks = {"early": (first, first + BLOCK - 1), "middle": (mid, mid + BLOCK - 1), "late": (last - BLOCK + 1, last)}
print(blocks)


# ## (a) Plate layout

# In[ ]:


layout = pcs.drop_duplicates("Metadata_Well")[["Metadata_Well", "plate_row", "plate_col", "treatment", "condition", "treatment_class"]]
layout["row_letter"] = layout["plate_row"].map(lambda r: chr(64 + r))
layout.to_csv(results_dir / "plate_layout.csv", index=False)
print("columns used by each primary class:")
print(layout.loc[layout.treatment_class != "unassigned"].groupby("treatment_class")["plate_col"].agg(lambda s: sorted(set(s))).to_string())


# ## (b) Position beyond treatment, and (c) well effects

# In[ ]:


rows, wellrows = [], []
for bname, (a, b) in blocks.items():
    sub = pcs.loc[pcs.Metadata_Time.between(a, b)]
    wmean = sub.groupby("Metadata_Well")[[f"PC{i}" for i in range(1, N_PC + 1)]].mean()
    meta = pcs.drop_duplicates("Metadata_Well").set_index("Metadata_Well")[["condition", "plate_row", "plate_col"]]
    d = wmean.join(meta)
    for i in range(1, N_PC + 1):
        pc = f"PC{i}"
        base = smf.ols(f"{pc} ~ C(condition)", d).fit()
        full = smf.ols(f"{pc} ~ C(condition) + plate_row + plate_col", d).fit()
        pos_only = smf.ols(f"{pc} ~ plate_row + plate_col", d).fit()
        f_p = anova_lm(base, full)["Pr(>F)"].iloc[1]
        # well effect: spread among replicate wells vs spread across time within a well
        between = sub.groupby(["condition", "Metadata_Well"])[pc].mean().groupby("condition").std(ddof=1).mean()
        within = sub.groupby("Metadata_Well")[pc].std(ddof=1).mean()
        rows.append({"block": bname, "pc": pc, "r2_condition": base.rsquared, "adj_r2_condition": base.rsquared_adj, "r2_condition_plus_position": full.rsquared,
                     "delta_r2_position": full.rsquared - base.rsquared, "r2_position_only": pos_only.rsquared,
                     "p_position_given_condition": f_p, "well_effect_ratio": between / within})
res = pd.DataFrame(rows)
res["q_position_given_condition"] = multipletests(res["p_position_given_condition"], method="fdr_bh")[1]
res.to_csv(results_dir / "positional_effects_by_pc.csv", index=False)
print("tests:", len(res), "| BH q < 0.05:", int((res.q_position_given_condition < 0.05).sum()))
res.pivot(index="pc", columns="block", values="delta_r2_position").loc[[f"PC{i}" for i in range(1, N_PC + 1)]].round(3)


# In[ ]:


print("PCs with BH q < 0.05 for position beyond treatment:")
print(res.loc[res.q_position_given_condition < 0.05, ["block", "pc", "delta_r2_position", "q_position_given_condition"]].round(4).to_string(index=False) or "none")
print("\nR2 of condition alone, adjusted for the 13 conditions fitted to 40 wells (chance level of the raw R2 is 12/39 = 0.31):")
print(res.loc[res.pc.isin(["PC1", "PC2", "PC3"]), ["block", "pc", "r2_condition", "adj_r2_condition"]].round(2).to_string(index=False))
print("\nposition alone explains (R2), PC1-PC3:")
print(res.loc[res.pc.isin(["PC1", "PC2", "PC3"]), ["block", "pc", "r2_position_only", "r2_condition"]].round(2).to_string(index=False))
print("\nwell effect ratio (median over PC1-10):", res.groupby("block")["well_effect_ratio"].median().round(2).to_dict())


# ## (d) Control wells only
# The four DMSO wells are the only condition spread over several columns (2, 3, 4) and rows, so they are the cleanest look at
# position with treatment held fixed. n = 4: descriptive, no test.

# In[ ]:


ctl = pcs.loc[(pcs.treatment == "DMSO") & pcs.Metadata_Time.between(*blocks["late"])]
ctl_means = ctl.groupby(["Metadata_Well", "plate_row", "plate_col"])[["PC1", "PC2", "PC3"]].mean().reset_index()
ctl_means["row_letter"] = ctl_means["plate_row"].map(lambda r: chr(64 + r))
print(ctl_means.round(2).to_string(index=False))
ctl_means.to_csv(results_dir / "control_wells_position_late.csv", index=False)


# ## Reading these results
# * **Position cannot be separated from treatment for the primary classes.** All Nigericin+LPS wells are in column 3 and all
#   Staurosporine wells in column 2, so the 6-v-6 pyroptosis-v-apoptosis contrast of module 4 is perfectly confounded with column.
# * **Even in the first 10 timepoints, condition explains far more than chance** (adjusted R² above). Either treatments act within
#   the first ~100 minutes or conditions differ at baseline by position or seeding. The data cannot tell which.
# * Only the tests in `positional_effects_by_pc.csv` with q < 0.05 show position *beyond* treatment, and with replicate wells
#   confined to the same block this is a low-power test. A non-significant result is not evidence that position is harmless.
# * Replicate wells of a condition differ from one another by about as much as one well varies over 100 minutes (well effect
#   ratio near or above 1), which is also visible as one track per well in the UMAP.

# ## (d) PCs mapped onto the physical plate
# Each well's PC score (mean over the same 10-timepoint blocks) is placed at its actual row and column. Two views per PC:
# the **raw score** (what the plate looks like, treatment and position together) and the **residual** after subtracting the mean
# of the well's own condition (what is left once treatment is removed; any pattern in it that follows row or column is a
# positional or well-specific effect). Gradients in the residual are tested with a Spearman correlation against plate row and
# plate column, n = 40 wells, BH-corrected over PC x block x axis.
# 
# Limits that follow from the layout: replicate wells of a condition sit in adjacent rows of one column, so a **row** gradient is
# estimable from residuals but a **column** gradient only from the few conditions split across columns (Flagellin, Thapsigargin,
# DMSO). The used wells (rows B-O, columns 2-4) are all away from the plate's outer edge (rows A/P, columns 1/24), so true edge
# evaporation is not testable here.

# In[ ]:


N_MAP = 4
mrows = []
for bname, (a, b) in blocks.items():
    sub = pcs.loc[pcs.Metadata_Time.between(a, b)]
    wm = sub.groupby("Metadata_Well")[[f"PC{i}" for i in range(1, N_MAP + 1)]].mean()
    meta = pcs.drop_duplicates("Metadata_Well").set_index("Metadata_Well")[["condition", "treatment", "plate_row", "plate_col"]]
    d = wm.join(meta)
    for i in range(1, N_MAP + 1):
        pc = f"PC{i}"
        d[f"{pc}_resid"] = d[pc] - d.groupby("condition")[pc].transform("mean")
        for wl, r in d.iterrows():
            mrows.append({"block": bname, "pc": pc, "well": wl, "plate_row": int(r.plate_row), "plate_col": int(r.plate_col),
                          "row_letter": chr(64 + int(r.plate_row)), "condition": r.condition, "value": r[pc], "residual": r[f"{pc}_resid"]})
plate_map = pd.DataFrame(mrows)
plate_map.to_csv(results_dir / "plate_pc_map.csv", index=False)

grad = []
for (bname, pc), g in plate_map.groupby(["block", "pc"]):
    for axis in ("plate_row", "plate_col"):
        rho, p = stats.spearmanr(g[axis], g["residual"])
        # the same for the raw score, for comparison with the residual
        rho_raw, p_raw = stats.spearmanr(g[axis], g["value"])
        grad.append({"block": bname, "pc": pc, "axis": axis, "rho_residual": rho, "p_residual": p, "rho_raw": rho_raw, "p_raw": p_raw})
grad = pd.DataFrame(grad)
grad["q_residual"] = multipletests(grad["p_residual"], method="fdr_bh")[1]
grad.round(3).to_csv(results_dir / "plate_pc_gradients.csv", index=False)
print(f"{len(grad)} tests; q < 0.05 for the residual (treatment removed): {(grad.q_residual < 0.05).sum()}")
grad.round(3).sort_values("p_residual").head(10)


# ## Reading the plate maps
# Figures are in `5.plot_EDA` (`plate_map_pc1..4.png`, `plate_pc_gradients.png`).
# * **The raw maps are dominated by time and treatment, not position.** PC1 moves from strongly negative (early) to positive (late)
#   on every well, and in the middle and late blocks columns 2 and 4 differ from column 3 as expected from their treatments.
# * **After removing each well's condition mean, the residual maps show no row or column gradient** that survives correction:
#   0 of 24 Spearman tests (PC1-4 x 3 blocks x row/column) have BH q < 0.05. The nominally strongest is late-block PC1 against row
#   (rho = -0.32, raw p = 0.04, q = 0.97). With 40 wells this can only detect fairly strong gradients, and a column gradient is
#   estimable only from the three conditions split across columns, so this is *absence of evidence for a gradient*, not evidence of none.
# * **This does not rescue the primary contrast.** The residual is defined within a condition, so it cannot reveal an offset shared by all
#   wells of a condition that sit in the same column. That offset is exactly what is confounded with treatment here.
