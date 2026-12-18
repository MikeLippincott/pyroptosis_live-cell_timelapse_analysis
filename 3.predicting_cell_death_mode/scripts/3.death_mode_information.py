#!/usr/bin/env python
# coding: utf-8

# # 3. What does each method reveal about the death mode, and how reliable is it? (Q2, Q3)
# * **Which classes are recognized.** Per-class probability of a correct call and where the errors go (confusion), per feature set and window.
# * **What drives the call.** The elastic-net coefficients of a model fitted on all 28 wells at four timepoints (6, 12, 24, 48 h), summed by stain and by feature family. Coefficients are in standardized units and one fit is descriptive; nothing here is a test.
# * **Reliability.** (i) Width of the well-level bootstrap interval on the accuracy curve; (ii) **dose generalization**: train on one dose of each class, test on the other dose (both directions).
#   A method whose call depends on the dose seen in training is less reliable for a new experiment. DMSO has no dose, so its four wells are split into two fixed pairs (B2 + M3 vs F4 + M4) to give the same train/test structure.
# 
# **Limit.** Each treated class occupies one plate column (column confound), so a "correct call" may partly be position. The first-timepoint accuracy in notebook 0 is the reference.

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
from utils.modeling import make_model
from utils.profiles import apply_window, load_window

results_dir = root_dir / "3.predicting_cell_death_mode/results"
pred = pd.read_parquet(results_dir / "well_predictions.parquet")
design = pd.read_csv(results_dir / "well_design.csv")
fs = pd.read_csv(results_dir / "feature_sets.csv")
_CACHE = ['per_class_recall.csv', 'confusion_mean_probability.csv', 'per_class_recall_over_time.csv', 'per_class_probabilities_over_time.csv', 'coefficients.parquet', 'coefficient_share_by_channel.csv', 'top_features_12h.csv', 'dose_generalization.csv', 'window_accuracy_ci.csv']
if all((results_dir / f).is_file() for f in _CACHE):
    print('Using cached 3.death_mode_information results in', results_dir)
    sys.exit(0)
SETS = {s: g.feature.tolist() for s, g in fs.groupby("feature_set")}
TRI = ["apoptosis", "control", "pyroptosis"]
wells = design.Metadata_Well.tolist()
true = design.treatment_class.to_numpy()
y = pd.Series(true).map({c: i for i, c in enumerate(TRI)}).to_numpy()
window = load_window(root_dir)
w_all = apply_window(pd.read_parquet(root_dir / "data/interim/well_level_feature_selected.parquet"), window)
_ALL_WINDOWS = {"0-6 h": (1, 36), "6-16 h": (37, 96), "16-32 h": (97, 192), "32-48 h": (193, 288)}
WINDOWS = {k: (a, min(b, int(window["end_timepoint"]))) for k, (a, b) in _ALL_WINDOWS.items() if a <= int(window["end_timepoint"])}


# ## Per-class probability of a correct call, and the confusion (mean predicted probability), by window

# In[ ]:


pred["window"] = pd.cut(pred.time, [0] + [b for _, b in WINDOWS.values()], labels=list(WINDOWS))
recall = pred.groupby(["feature_set", "window", "true"], observed=True).frac_correct.mean().rename("p_correct").reset_index()
recall.to_csv(results_dir / "per_class_recall.csv", index=False)
long = pred.melt(id_vars=["feature_set", "window", "true", "time", "well"], value_vars=[f"p_{c}" for c in TRI], var_name="predicted", value_name="p")
long["predicted"] = long.predicted.str[2:]
conf = long.groupby(["feature_set", "window", "true", "predicted"], observed=True).p.mean().rename("mean_probability").reset_index()
conf.to_csv(results_dir / "confusion_mean_probability.csv", index=False)
pred.groupby(["feature_set", "time", "true"]).frac_correct.mean().rename("p_correct").reset_index().to_csv(results_dir / "per_class_recall_over_time.csv", index=False)
long.groupby(["feature_set", "time", "true", "predicted"]).p.mean().rename("mean_probability").reset_index().to_csv(results_dir / "per_class_probabilities_over_time.csv", index=False)
print("probability of a correct call (chance 0.33):")
recall.pivot_table(index=["feature_set", "true"], columns="window", values="p_correct", observed=True).round(2)


# In[ ]:


print("where the errors go, 6-16 h: rows = true class, columns = predicted")
conf.loc[conf.window == "6-16 h"].pivot_table(index=["feature_set", "true"], columns="predicted", values="mean_probability", observed=True).round(2)


# ## What drives the call: coefficient weight by stain and feature family (fit on all 28 wells)

# In[ ]:


GRID = [t for t in [37, 73, 145, 288] if t <= int(window["end_timepoint"])]
def fit_coef(s, t):
    warnings.simplefilter("ignore")
    X = w_all.loc[w_all.Metadata_Time == t].set_index("Metadata_Well").loc[wells, SETS[s]].to_numpy(float)
    m = make_model().fit(X, y)
    coef = m[-1].coef_
    return pd.DataFrame({"feature_set": s, "time": t, "feature": np.tile(SETS[s], len(m[-1].classes_)),
                         "class": np.repeat([TRI[i] for i in m[-1].classes_], len(SETS[s])), "coef": coef.ravel()})
coefs = pd.concat(Parallel(n_jobs=24)(delayed(fit_coef)(s, t) for s in SETS for t in GRID), ignore_index=True)
coefs = coefs.merge(fs[["feature_set", "feature", "channel", "category", "family"]].drop_duplicates(["feature_set", "feature"]), on=["feature_set", "feature"])
coefs["channel"] = coefs.channel.fillna("").replace("", "shape")
coefs["abs_coef"] = coefs.coef.abs()
coefs.to_parquet(results_dir / "coefficients.parquet")
share = coefs.groupby(["feature_set", "time", "class", "channel"]).abs_coef.sum().reset_index()
share["share"] = share.abs_coef / share.groupby(["feature_set", "time", "class"]).abs_coef.transform("sum")
share.to_csv(results_dir / "coefficient_share_by_channel.csv", index=False)
nz = coefs.groupby(["feature_set", "time"]).apply(lambda g: (g.groupby("feature").coef.apply(lambda s: (s != 0).any())).sum(), include_groups=False).unstack("time")
print("features with a non-zero coefficient in at least one class:"); print(nz)
share.loc[share.time == 73].pivot_table(index=["feature_set", "class"], columns="channel", values="share").round(2)


# In[ ]:


top = (coefs.loc[(coefs.time == 73) & coefs.feature_set.isin(["hci_nuclei", "sytox_nuclei"])].sort_values("abs_coef", ascending=False)
       .groupby(["feature_set", "class"]).head(5)[["feature_set", "class", "feature", "coef"]])
top.to_csv(results_dir / "top_features_12h.csv", index=False)
top.round(2).reset_index(drop=True)


# ## Reliability (1): dose generalization (train on one dose, test on the other)

# In[ ]:


dose_label = design.apply(lambda r: ("high" if r.dose == design.loc[design.treatment == r.treatment, "dose"].max() else "low")
                          if r.treatment_class != "control" else ("low" if r.Metadata_Well in ("B2", "M3") else "high"), axis=1).to_numpy()
print(pd.crosstab(design.treatment_class, dose_label))
GRID_T = list(range(1, 289, 4))

def dose_task(s, t):
    warnings.simplefilter("ignore")
    X = w_all.loc[w_all.Metadata_Time == t].set_index("Metadata_Well").loc[wells, SETS[s]].to_numpy(float)
    out = []
    for train, test in (("low", "high"), ("high", "low")):
        tr, te = dose_label == train, dose_label == test
        m = make_model().fit(X[tr], y[tr])
        pr = m.predict(X[te])
        ba = np.mean([np.mean(pr[y[te] == c] == c) for c in np.unique(y[te])])
        out.append({"feature_set": s, "time": t, "train_dose": train, "test_dose": test, "balanced_accuracy": ba})
    return out
dose = pd.DataFrame([r for ch in Parallel(n_jobs=30)(delayed(dose_task)(s, t) for s in SETS for t in GRID_T) for r in ch])
dose.to_csv(results_dir / "dose_generalization.csv", index=False)
dose["window"] = pd.cut(dose.time, [0] + [b for _, b in WINDOWS.values()], labels=list(WINDOWS))
dose.groupby(["feature_set", "window"], observed=True).balanced_accuracy.mean().unstack("window").round(2)


# ## Reliability (2): width of the well-level bootstrap interval on the accuracy curve, by window

# In[ ]:


rng = np.random.default_rng(42)
B = 2000
rows = []
for s in SETS:
    g = pred.loc[pred.feature_set == s]
    for wn, (lo, hi) in WINDOWS.items():
        gw = g.loc[g.time.between(lo, hi)].groupby("well").frac_correct.mean().loc[wells].to_numpy()
        stat = np.empty(B)
        for i in range(B):
            idx = np.concatenate([rng.choice(np.flatnonzero(true == c), (true == c).sum()) for c in TRI])
            stat[i] = np.mean([gw[idx][true[idx] == c].mean() for c in TRI])
        rows.append({"feature_set": s, "window": wn, "ba": np.mean([gw[true == c].mean() for c in TRI]), "ci_low": np.percentile(stat, 2.5), "ci_high": np.percentile(stat, 97.5)})
ci = pd.DataFrame(rows); ci["ci_width"] = ci.ci_high - ci.ci_low
ci.to_csv(results_dir / "window_accuracy_ci.csv", index=False)
ci.pivot(index="feature_set", columns="window", values="ci_width").round(2)


# ## Reading these results
# * **Which death modes are recognized.** At 6-16 h the HCI nuclei profile calls apoptosis 0.97, pyroptosis 0.91 and control 0.81 correctly; the SYTOX nuclei profile 0.77, 0.74 and 0.67; SYTOX intensity 0.52, 0.45 and 0.40, i.e. barely above chance (0.33) for pyroptosis and control. By 32-48 h SYTOX intensity reaches 0.83 (apoptosis), 0.90 (pyroptosis) and 0.74 (control).
# * **Where the errors go.** Confusion is mostly with control. HCI nuclei at 6-16 h: control is called pyroptosis 0.22 of the time and pyroptosis is called control 0.16; apoptosis and pyroptosis are confused with each other only 0.11. SYTOX intensity at 6-16 h sends pyroptosis to control (0.39) and apoptosis (0.22) about as often as to itself (0.39): early SYTOX cannot tell pyroptosis from untreated wells, as expected before membrane permeabilization.
# * **Do the methods reveal different death modes?** Intensity-only sets do not separate apoptosis from pyroptosis early (SYTOX) or are dominated by one or two stains: in HCI intensity at 12 h the apoptosis call is carried 61% by CL488, the pyroptosis call 54% by CL640 and 46% by NucleoLive. That is a descriptive weight share from one fit on 28 wells, not a test, and the classes are confounded with plate column.
# * **The SYTOX nuclei-profile model is mostly a shape model.** 56-77% of its coefficient weight at 12 h sits on Nuclei AreaShape features (shared with the HCI sets); only 23-44% on SYTOX stain features. Differences in 1a and 1c therefore partly reflect the HCI sets' extra stains, not SYTOX being worse as a stain. The intensity-only comparison is the clean one.
# * **Reliability.** Training on one dose and testing on the other lowers accuracy for every set: HCI nuclei 0.57 / 0.69 / 0.77 / 0.61 across the four windows, SYTOX nuclei 0.52 / 0.54 / 0.64 / 0.60, SYTOX intensity 0.34 / 0.39 / 0.62 / 0.74. HCI nuclei generalizes best between doses through 32 h; SYTOX intensity generalizes best at the end (0.74), as it does within a dose. Bootstrap interval widths are 0.09-0.28; the intensity-only sets are the least certain (0.13-0.28), the HCI nuclei profile the most (0.09-0.17).
# * **Limits.** DMSO dose halves are an arbitrary split of 4 wells (2 + 2). One fit per timepoint, 28 wells, nominal time, one plate.
