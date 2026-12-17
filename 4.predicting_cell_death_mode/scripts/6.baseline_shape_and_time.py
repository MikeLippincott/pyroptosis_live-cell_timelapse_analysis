#!/usr/bin/env python
# coding: utf-8

# # Baseline-adjusted features, a shape-only baseline, and time as a variable
# Three checks that notebook `0.train_model` left open (see its closing cell and the README limits).
#
# 1. **Baseline-adjusted (delta) features.** Notebook 0 shows HCI sets already classify at $t=1$, before drugs can act, so part of the early HCI lead is a well offset. Each well's own start is subtracted:
#
# $$\Delta x_{w,j,t} = x_{w,j,t} - \frac{1}{3}\sum_{s=1}^{3} x_{w,j,s}$$
#
#    The baseline uses only timepoints 1-3 of the same well, so nothing from later timepoints or other wells enters. Absolute features stay the primary representation; delta is the sensitivity analysis.
# 2. **Shape-only baseline.** Nuclei AreaShape features alone (identical in every `*_nuclei` set). If shape alone does as well as a stain, that stain adds nothing.
# 3. **Time as a variable.** One pooled model over all (well, timepoint) rows with time as a feature, folds assigned by well so all timepoints of a well stay together. A time-only model is the reference: every well is imaged at the same times, so time carries no class information and must sit at chance.
#
# Design is the same as notebook 0: three classes, whole-well hold-out, 3 folds $\times$ 10 repeats, the same fold assignments, elastic net with $C=1$, $\ell_1$ ratio $0.5$ (not tuned). To keep this check cheap the per-timepoint models use every 6th timepoint (hourly, $t=1,7,\dots,283$). Chance is $1/3$.

# In[1]:

import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from nas_path_package.core import init_notebook

root_dir, in_notebook = init_notebook()
sys.path.insert(0, str(root_dir))
from utils.modeling import (balanced_accuracy_from_correct, cv_well_scores, delta_from_baseline, fold_matrix,
                            load_wells, oof_probabilities)
from utils.profiles import apply_window, load_window

module = root_dir / "4.predicting_cell_death_mode"
results_dir = module / "results"
window = load_window(root_dir)
w = apply_window(load_wells(root_dir), window)
man = pd.read_parquet(root_dir / "data/interim/feature_manifest.parquet")
man = man.loc[~man.id_like]
sets_table = pd.read_csv(results_dir / "feature_sets.csv")
SETS = {s: g.feature.tolist() for s, g in sets_table.groupby("feature_set")}
nuc = man.loc[man.compartment == "Nuclei"]
SETS["shape_only"] = nuc.loc[nuc.category == "AreaShape", "feature"].tolist()
SETS = {s: SETS[s] for s in ("hci_nuclei", "sytox_nuclei", "hci_intensity", "sytox_intensity", "shape_only")}
assert all(f in w.columns for fs in SETS.values() for f in fs)
print({s: len(f) for s, f in SETS.items()})

# ## Wells, labels and folds (identical to notebook 0)

# In[2]:

TRI = ["apoptosis", "control", "pyroptosis"]
d = w.loc[w.treatment_class.isin(TRI)]
design = pd.read_csv(results_dir / "well_design.csv")
wells = design.Metadata_Well.tolist()
y = design.treatment_class.map({c: i for i, c in enumerate(TRI)}).to_numpy()
folds = fold_matrix(pd.Series(y, index=wells)).to_numpy()
all_cols = sorted({f for fs in SETS.values() for f in fs})
d_delta = delta_from_baseline(d, all_cols)
times = list(range(1, int(d.Metadata_Time.max()) + 1, 6))
# the delta baseline must come only from timepoints before the ones being scored
first3 = d_delta.loc[d_delta.Metadata_Time <= 3].groupby("Metadata_Well")[all_cols].mean()
assert np.allclose(first3.to_numpy(), 0, atol=1e-8), "delta baseline is not the mean of each well's first three timepoints"
print(len(times), "timepoints,", len(wells), "wells")

# ## Per-timepoint models: absolute vs baseline-adjusted, and shape only

# In[3]:

def table(frame):
    return {t: g.sort_values("Metadata_Well").set_index("Metadata_Well").loc[wells] for t, g in frame.groupby("Metadata_Time")}

REPR = {"absolute": table(d), "delta": table(d_delta)}
jobs = [(rep, s, t) for rep in REPR for s in SETS for t in times if not (rep == "delta" and s == "shape_only")]

def task(rep, s, t):
    warnings.simplefilter("ignore")
    return cv_well_scores(REPR[rep][t][SETS[s]].to_numpy(float), y, folds, 3)

out = Parallel(n_jobs=30, batch_size=2)(delayed(task)(*j) for j in jobs)
rows = []
for (rep, s, t), (c, p, bad) in zip(jobs, out):
    rows.append({"representation": rep, "feature_set": s, "time": t,
                 "balanced_accuracy": balanced_accuracy_from_correct(c, y), "n_nonconverged_fits": bad})
per_time = pd.DataFrame(rows)
per_time.to_csv(results_dir / "baseline_adjusted_balanced_accuracy.csv", index=False)
per_time["part"] = pd.cut(per_time.time, [0, 36, 96, 192, 288], labels=["0-6 h", "6-16 h", "16-32 h", "32-48 h"])
print("t = 1:"); print(per_time.loc[per_time.time == 1].pivot(index="feature_set", columns="representation", values="balanced_accuracy").round(2))
per_time.groupby(["representation", "feature_set", "part"], observed=True).balanced_accuracy.mean().unstack("part").round(2)

# ## Pooled model with time as a variable
# Rows are (well, timepoint) pairs. Time enters as a standardized column ($t$ in nominal hours). Out-of-fold probabilities come from folds that put every timepoint of a well in one fold. Balanced accuracy is computed per part of the run from the row-level correct fraction (mean over repeats), and the class mean is taken over rows of that class, so each class counts equally.

# In[4]:

pool = d.loc[d.Metadata_Time.isin(times)].sort_values(["Metadata_Well", "Metadata_Time"]).reset_index(drop=True)
well_index = {wl: i for i, wl in enumerate(wells)}
pool_y = pool.Metadata_Well.map(well_index).map(lambda i: y[i]).to_numpy()
pool_hours = ((pool.Metadata_Time.to_numpy() - 1) * 10 / 60)[:, None]
pool_folds = np.stack([f[pool.Metadata_Well.map(well_index).to_numpy()] for f in folds])   # (repeats, rows): same fold for all rows of a well

POOLED = {"time_only": None, "hci_nuclei": "hci_nuclei", "hci_nuclei+time": "hci_nuclei", "sytox_nuclei": "sytox_nuclei",
          "sytox_nuclei+time": "sytox_nuclei", "shape_only": "shape_only", "shape_only+time": "shape_only"}

def pooled_task(name):
    warnings.simplefilter("ignore")
    cols = SETS[POOLED[name]] if POOLED[name] else []
    X = pool[cols].to_numpy(float)
    if name == "time_only" or name.endswith("+time"):
        X = np.hstack([X, pool_hours])
    correct = np.zeros(len(pool_y)); bad = 0
    for f in pool_folds:
        p, n = oof_probabilities(X, pool_y, f, np.arange(3))
        correct += (p.argmax(1) == pool_y); bad += n
    return correct / len(pool_folds), bad

res = Parallel(n_jobs=7)(delayed(pooled_task)(n) for n in POOLED)
rows = []
for name, (c, bad) in zip(POOLED, res):
    df = pd.DataFrame({"model": name, "time": pool.Metadata_Time, "true": pool_y, "correct": c})
    df["part"] = pd.cut(df.time, [0, 36, 96, 192, 288], labels=["0-6 h", "6-16 h", "16-32 h", "32-48 h"])
    for part, g in [("all", df)] + [(str(k), g) for k, g in df.groupby("part", observed=True)]:
        rows.append({"model": name, "part": part, "balanced_accuracy": g.groupby("true").correct.mean().mean(),
                     "n_nonconverged_fits": bad})
pooled = pd.DataFrame(rows)
pooled.to_csv(results_dir / "pooled_time_model.csv", index=False)
pooled.pivot(index="model", columns="part", values="balanced_accuracy").round(2)[["0-6 h", "6-16 h", "16-32 h", "32-48 h", "all"]]

# ## Reading these results
# Balanced accuracy (chance $=1/3$) by window 0-6 / 6-16 / 16-32 / 32-48 h. No fit failed to converge.
#
# | Model | 0-6 h | 6-16 h | 16-32 h | 32-48 h |
# |---|---|---|---|---|
# | HCI nuclei, absolute | 0.73 | 0.89 | 0.96 | 0.94 |
# | HCI nuclei, baseline-adjusted | 0.71 | 0.81 | 0.93 | 0.95 |
# | SYTOX nuclei, absolute | 0.67 | 0.70 | 0.88 | 0.91 |
# | SYTOX nuclei, baseline-adjusted | 0.57 | 0.68 | 0.89 | 0.90 |
# | HCI intensity, absolute | 0.76 | 0.78 | 0.85 | 0.85 |
# | HCI intensity, baseline-adjusted | 0.72 | 0.80 | 0.77 | 0.65 |
# | SYTOX intensity, absolute | 0.48 | 0.46 | 0.69 | 0.81 |
# | SYTOX intensity, baseline-adjusted | 0.54 | 0.48 | 0.73 | 0.81 |
# | Shape only (48 Nuclei AreaShape) | 0.71 | 0.76 | 0.73 | 0.77 |
#
# * **Baseline subtraction does not remove the early HCI classification.** At $t=1$ the delta features still score 0.78 (HCI) and 0.76 (SYTOX intensity). The delta at $t=1$ is $x_1$ minus the mean of $x_1..x_3$, a tiny quantity that the scaler stretches to unit variance, so it is not evidence of an offset-free signal. It shows that the first frames' own noise or drift already differs between wells by position. Treat the first window as uninformative about death mode for every set.
# * **Shape alone reaches 0.71-0.77 from the first window.** Shape is identical in every `*_nuclei` set, so the SYTOX nuclei-profile result is mostly shape. The clean stain comparison is still the intensity-only pair, where HCI leads in the 0-6 h and 6-16 h windows in the absolute representation (0.76 vs 0.48, 0.78 vs 0.46) and SYTOX catches up by 32-48 h (0.81 vs 0.85).
# * **HCI nuclei beat shape alone only from 6 h on** (0.89 vs 0.76 in 6-16 h, 0.96 vs 0.73 in 16-32 h), so the stain intensity and texture features carry information beyond shape from about 6 h.
# * **Time carries no class information, as designed.** The time-only model sits at 0.32 in every window. Adding time changes HCI nuclei by 0.00 and SYTOX nuclei by +0.03 overall (0.79 to 0.82), which is a gain from letting the model rescale features over time and not a time signal.
# * **Pooled HCI nuclei reaches 1.00 in the last window.** Pooling over timepoints from the same wells does not make this a stronger test, because whole wells are held out but only 16 wells share the plate-column confound. Do not read the 1.00 as better than the per-timepoint 0.94-0.96.
# * **Limits.** 16 wells, one plate, treatment confounded with plate column; delta uses the first 30 nominal minutes as baseline, before drugs are known to act, but that interval was fixed and not checked against the actual treatment time; per-timepoint models use every 6th frame (hourly).
