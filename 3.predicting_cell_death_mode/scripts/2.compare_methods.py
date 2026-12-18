#!/usr/bin/env python
# coding: utf-8

# # 2. Is there a difference between HCI and SYTOX? (Q1)
# **Null hypothesis.** HCI and SYTOX features determine a well's death mode equally well.
# 
# **Tests, in the order of strength of assumption.** The unit is the **well** (6 apoptosis, 6 pyroptosis, 4 control), never the cell, FOV or timepoint.
# 1. **Paired well-bootstrap CI.** For each comparison and window of the run, the per-well correct-call rate (mean over the timepoints of the window) under method A minus method B.
#    The statistic is the class-balanced mean difference. Wells are resampled within class (5000 times) to give a 95% interval.
# 2. **Paired sign-flip permutation test (exact).** Under the null, swapping the two methods inside a well changes nothing, so the sign of each well's difference is exchangeable. All 2^16 sign patterns are enumerated.
#    Two-sided p-value on the class-balanced mean difference.
# 3. **Wilcoxon signed-rank test** on the 16 per-well differences (secondary formal test across wells).
# 4. **Label-permutation null for each method alone** (is a method above chance at all?): class labels are permuted across wells, the whole cross-validation re-run, 100 permutations at 8 timepoints.
# 
# **Multiple testing.** 4 comparisons x 4 windows = 16 paired tests; Benjamini-Hochberg q-values are given across all 16 for each test family.
# **What a "significant" difference means here.** Effect size (accuracy difference and interval) is the headline. 28 wells on one plate, treatments confined to plate columns,
# and rows of one well are dependent, so p-values describe this plate, not a population of experiments.
# Windows: 0-6 h (timepoints 1-36), 6-16 h (37-96), 16-32 h (97-192), 32-48 h (193-288).

# In[ ]:


import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, warnings, itertools
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
from nas_path_package.core import init_notebook, nas_path_check

root_dir, in_notebook = init_notebook()
data_dir = nas_path_check(root_dir, nas_name="bandicoot")
sys.path.insert(0, str(root_dir))
from utils.modeling import balanced_accuracy_from_correct, cv_well_scores, fold_matrix
from utils.profiles import apply_window, load_window

results_dir = root_dir / "3.predicting_cell_death_mode/results"
pred = pd.read_parquet(results_dir / "well_predictions.parquet")
design = pd.read_csv(results_dir / "well_design.csv")
_CACHE = ['paired_tests.csv', 'permutation_null.csv']
if all((results_dir / f).is_file() for f in _CACHE):
    print('Using cached 2.compare_methods results in', results_dir)
    sys.exit(0)
TRI = ["apoptosis", "control", "pyroptosis"]
COMPARISONS = {"1a nuclei profile: HCI vs SYTOX": ("hci_nuclei", "sytox_nuclei"),
               "1b intensity only: HCI vs SYTOX": ("hci_intensity", "sytox_intensity"),
               "1c nuclei profile: NucleoLive vs SYTOX": ("nucleolive_nuclei", "sytox_nuclei"),
               "1d intensity only: NucleoLive vs SYTOX": ("nucleolive_intensity", "sytox_intensity")}
_ALL_WINDOWS = {"0-6 h": (1, 36), "6-16 h": (37, 96), "16-32 h": (97, 192), "32-48 h": (193, 288)}
WINDOWS = {k: (a, min(b, int(window["end_timepoint"]))) for k, (a, b) in _ALL_WINDOWS.items() if a <= int(window["end_timepoint"])}
wells = design.Metadata_Well.tolist()
true = design.treatment_class.to_numpy()
cls_w = np.array([[1 / (3 * np.sum(true == c)) if t == c else 0 for t in true] for c in TRI]).sum(0)   # weight of each well in the balanced mean

# per-well correct-call rate in each window and set: (n_wells,)
def window_rate(s, lo, hi):
    g = pred.loc[(pred.feature_set == s) & pred.time.between(lo, hi)].groupby("well").frac_correct.mean()
    return g.loc[wells].to_numpy()


# ## Paired tests per comparison and window

# In[ ]:


rng = np.random.default_rng(42)
B = 5000
signs = np.array(list(itertools.product([1, -1], repeat=len(wells))), dtype=np.int8)   # 65,536 x 16
rows = []
for name, (a, b) in COMPARISONS.items():
    for wn, (lo, hi) in WINDOWS.items():
        ra, rb = window_rate(a, lo, hi), window_rate(b, lo, hi)
        diff = ra - rb
        obs = float(diff @ cls_w)
        bs = np.empty(B)
        for i in range(B):
            idx = np.concatenate([rng.choice(np.flatnonzero(true == c), (true == c).sum()) for c in TRI])
            bs[i] = np.mean([diff[idx][true[idx] == c].mean() for c in TRI])
        null = signs @ (diff * cls_w)
        p_perm = float(np.mean(np.abs(null) >= abs(obs) - 1e-12))
        try:
            p_w = float(wilcoxon(diff, zero_method="wilcox").pvalue) if np.any(diff != 0) else 1.0
        except ValueError:
            p_w = 1.0
        rows.append({"comparison": name, "window": wn, "method_a": a, "method_b": b, "ba_a": float(ra @ cls_w), "ba_b": float(rb @ cls_w),
                     "diff_ba": obs, "ci_low": np.percentile(bs, 2.5), "ci_high": np.percentile(bs, 97.5),
                     "p_sign_flip": p_perm, "p_wilcoxon": p_w, "wells_a_better": int((diff > 0).sum()), "wells_b_better": int((diff < 0).sum())})
tests = pd.DataFrame(rows)
for col in ("p_sign_flip", "p_wilcoxon"):
    tests["q_" + col[2:]] = multipletests(tests[col], method="fdr_bh")[1]
tests.to_csv(results_dir / "paired_tests.csv", index=False)
tests.round(3).set_index(["comparison", "window"])[["ba_a", "ba_b", "diff_ba", "ci_low", "ci_high", "p_sign_flip", "q_sign_flip", "p_wilcoxon", "q_wilcoxon", "wells_a_better", "wells_b_better"]]


# ## Is each method above chance? Label-permutation null (whole cross-validation re-run)

# In[ ]:


w_all = apply_window(pd.read_parquet(root_dir / "data/interim/well_level_feature_selected.parquet"), load_window(root_dir))
w_all = w_all.sort_values(["Metadata_Time", "Metadata_Well"])
fs = pd.read_csv(results_dir / "feature_sets.csv")
SETS = {s: g.feature.tolist() for s, g in fs.groupby("feature_set")}
y = pd.Series(true).map({c: i for i, c in enumerate(TRI)}).to_numpy()
folds = fold_matrix(pd.Series(y, index=wells)).to_numpy()
GRID = [t for t in [1, 6, 12, 24, 48, 96, 144, 192, 288] if t <= int(window["end_timepoint"])]
NPERM = 100

def perm_task(s, t, seed):
    warnings.simplefilter("ignore")
    X = w_all.loc[w_all.Metadata_Time == t].set_index("Metadata_Well").loc[wells, SETS[s]].to_numpy(float)
    if seed < 0:
        yy, ff = y, folds
    else:
        yy = np.random.default_rng(seed).permutation(y)
        ff = fold_matrix(pd.Series(yy, index=wells)).to_numpy()
    c, _, _ = cv_well_scores(X, yy, ff, 3)
    return balanced_accuracy_from_correct(c, yy)

jobs = [(s, t, k) for s in SETS for t in GRID for k in range(-1, NPERM)]
res = Parallel(n_jobs=30, batch_size=8)(delayed(perm_task)(s, t, k) for s, t, k in jobs)
pn = pd.DataFrame(jobs, columns=["feature_set", "time", "perm"]).assign(ba=res)
obs_ba = pn.loc[pn.perm < 0].set_index(["feature_set", "time"]).ba
null = pn.loc[pn.perm >= 0].groupby(["feature_set", "time"]).ba
perm_tab = pd.DataFrame({"observed_ba": obs_ba, "null_mean": null.mean(), "null_q95": null.quantile(0.95),
                         "p_perm": null.apply(lambda s: np.nan)}).reset_index()
for i, r in perm_tab.iterrows():
    nv = pn.loc[(pn.feature_set == r.feature_set) & (pn.time == r.time) & (pn.perm >= 0), "ba"].to_numpy()
    perm_tab.loc[i, "p_perm"] = (1 + np.sum(nv >= r.observed_ba - 1e-12)) / (1 + len(nv))
perm_tab["hours"] = (perm_tab.time - 1) / 6
perm_tab.to_csv(results_dir / "permutation_null.csv", index=False)
print(f"smallest attainable p = {1 / (NPERM + 1):.3f}")
perm_tab.pivot(index="feature_set", columns="time", values="observed_ba").round(2)


# In[ ]:


perm_tab.pivot(index="feature_set", columns="time", values="p_perm").round(3)


# ## Reading these results
# * **HCI vs SYTOX, nuclei profile (1a): HCI is more accurate in every window**, by +0.09 (95% CI 0.05-0.12), +0.17 (0.14-0.20), +0.08 (0.05-0.11) and +0.04 (0.01-0.09) from the first to the last window (BH q <= 0.004 for the sign-flip test in all four). The advantage peaks at 6-16 h and shrinks late.
# * **Intensity only (1b): HCI leads early and the methods converge late**: +0.27 (0-6 h), +0.34 (6-16 h), +0.17 (16-32 h), +0.04 (32-48 h; CI -0.02 to 0.11, q = 0.38). In the last window SYTOX intensity is as good as HCI intensity.
# * **NucleoLive alone vs SYTOX.** Profile (1c): NucleoLive leads at 6-16 h (+0.16, q < 0.001), SYTOX leads at 16-32 h (-0.08, q < 0.001), no difference late (+0.01). Intensity (1d): NucleoLive leads at 6-16 h (+0.21, q = 0.005); SYTOX intensity is better late (-0.16, CI -0.30 to -0.01, q = 0.13, not significant after correction). So one HCI stain gives an earlier but not a better-in-the-end call than SYTOX.
# * **Two tests agree.** The exact sign-flip test and Wilcoxon give the same pattern; where they differ (1c at 32-48 h, Wilcoxon q = 0.03, sign-flip q = 1.0) the difference is tiny and inconsistent across wells.
# * **Above chance (label permutation, 100 permutations, smallest possible p = 0.01).** The HCI nuclei and HCI intensity sets are above chance at every grid timepoint, including t = 1 (the offset from notebook 0). SYTOX nuclei is above chance from 6 h (p = 0.01-0.09 at 12-96 h; not at t = 1, p = 0.13, nor at 48, p = 0.09). The NucleoLive sets are above chance at most grid points but not at t = 1 (nuclei, p = 0.12) or 6 h (intensity, p = 0.24). SYTOX intensity is not distinguishable from chance (p 0.06-0.21) until t = 192 (about 32 h).
# * **What this does and does not show.** It shows that on this plate HCI features identify the death-mode class earlier than SYTOX features and equally well at the end. It does not show a biological mechanism: with treatment confounded with plate column, 28 wells and a t = 1 offset, "earlier" partly means "differs earlier by well offset". The p-values refer to this plate only.
