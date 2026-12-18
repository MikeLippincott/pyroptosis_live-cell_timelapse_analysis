#!/usr/bin/env python
# coding: utf-8

# # 1. Response curve: where does the classifier's accuracy start to rise?
# **Question (Q3, "quicker").** For each feature set, at what time does the ability to call a well's death mode begin, and how fast does it improve?
# 
# **Response curve.** For a feature set the response is its balanced accuracy over time (mean per-class probability of a correct call; chance 1/3), computed from the
# well-level out-of-fold predictions of notebook 0. A response that starts near its baseline, rises, and levels off follows the logistic growth ODE
# 
# dy/dt = r (y - b) (1 - (y - b) / (K - b)),   y(0) = b + small,
# 
# whose solution is y(t) = b + (K - b) / (1 + exp(-r (t - t_mid))).
# * `b` baseline accuracy (what the features give before the process starts), `K` plateau, `r` growth rate (1/h), `t_mid` time of the steepest rise.
# * **Slope shift (`t_knee`)** = the time at which the slope starts to rise fastest, i.e. the maximum of the second derivative: `t_mid - ln(2 + sqrt(3)) / r`. This is the point where the slope changes, used as the onset of the response.
# * `t_90` = `t_mid + ln(9) / r`, when the curve has covered 90% of the way from `b` to `K`. `max_slope` = `r (K - b) / 4` accuracy per hour.
# 
# **Uncertainty.** Wells are resampled with replacement within each class (1000 times, the same resample for every feature set) and the ODE solution is re-fitted to each resampled curve,
# so differences between methods are paired. Fits that do not converge, or hit a parameter bound, are counted and reported.
# **Limits.** Time is nominal (10 min per frame). The logistic form cannot follow a decline after the peak; the fit R² is reported so poor fits are visible. The onset is only interpretable relative to the baseline `b`:
# a high `b` at t = 1 is position or staining offset, not a death mode.

# In[ ]:


import sys, warnings
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import curve_fit
from nas_path_package.core import init_notebook, nas_path_check

root_dir, in_notebook = init_notebook()
data_dir = nas_path_check(root_dir, nas_name="bandicoot")
sys.path.insert(0, str(root_dir))
from utils.profiles import MINUTES_PER_TIMEPOINT

results_dir = root_dir / "3.predicting_cell_death_mode/results"
pred = pd.read_parquet(results_dir / "well_predictions.parquet")
_CACHE = ['ode_fit_observed.csv', 'ode_fit_bootstrap.parquet', 'ode_fit_summary.csv', 'ode_timing_differences.csv']
if all((results_dir / f).is_file() for f in _CACHE):
    print('Using cached 1.response_curve_ode results in', results_dir)
    sys.exit(0)
TRI = ["apoptosis", "control", "pyroptosis"]
sets = list(pred.feature_set.unique())
times = np.sort(pred.time.unique())
hours = (times - 1) * MINUTES_PER_TIMEPOINT / 60


# ## The model: check the closed form against a numerical solution of the ODE

# In[ ]:


def logistic(t, b, K, r, t_mid):
    return b + (K - b) / (1 + np.exp(-r * (t - t_mid)))

b, K, r, t_mid = 0.4, 0.95, 0.5, 10.0
sol = solve_ivp(lambda t, y: r * (y - b) * (1 - (y - b) / (K - b)), (0, 48), [logistic(0, b, K, r, t_mid)], t_eval=np.linspace(0, 48, 200), rtol=1e-10, atol=1e-12)
assert np.allclose(sol.y[0], logistic(sol.t, b, K, r, t_mid), atol=1e-6)
print("closed form matches the numerical ODE solution: max abs difference", float(np.abs(sol.y[0] - logistic(sol.t, b, K, r, t_mid)).max()))

KNEE_SHIFT = np.log(2 + np.sqrt(3))
def fit(y):
    """Fit the logistic ODE solution to one curve. Returns a dict, or None if it does not converge."""
    lo = [0.0, 0.0, 0.01, 0.0]; hi = [1.0, 1.0, 20.0, hours.max()]
    b0 = float(np.mean(y[:6])); K0 = float(np.mean(y[-36:]))
    half = b0 + (K0 - b0) / 2
    above = np.flatnonzero(y >= half); t0 = hours[above[0]] if len(above) else hours.mean()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p, _ = curve_fit(logistic, hours, y, p0=[b0, K0, 0.5, t0], bounds=(lo, hi), maxfev=20000)
    except (RuntimeError, ValueError):
        return None
    b, K, r, t_mid = p
    resid = y - logistic(hours, *p)
    return {"b": b, "K": K, "r": r, "t_mid": t_mid, "t_knee": t_mid - KNEE_SHIFT / r, "t_90": t_mid + np.log(9) / r,
            "max_slope": r * (K - b) / 4, "r2": 1 - resid.var() / y.var() if y.var() > 0 else np.nan,
            "at_bound": bool(np.any(np.isclose(p, lo, atol=1e-6) | np.isclose(p, hi, atol=1e-6)))}


# ## Per-well correct-call curves, and the observed fit

# In[ ]:


# curves[set][class] = (n_wells_in_class, n_times) matrix of the per-well fraction of repeats correct
curves = {s: {c: g.pivot(index="well", columns="time", values="frac_correct").to_numpy()
              for c, g in pred.loc[pred.feature_set == s].groupby("true")} for s in sets}

def curve_ba(cv, idx=None):
    """Balanced accuracy curve; idx[c] are resampled row indices of class c."""
    return np.mean([(cv[c] if idx is None else cv[c][idx[c]]).mean(0) for c in TRI], axis=0)

def curve_class(cv, c, idx=None):
    return (cv[c] if idx is None else cv[c][idx[c]]).mean(0)

targets = ["balanced accuracy"] + TRI
def target_curve(cv, tg, idx=None):
    return curve_ba(cv, idx) if tg == "balanced accuracy" else curve_class(cv, tg, idx)

obs = []
for s in sets:
    for tg in targets:
        f = fit(target_curve(curves[s], tg))
        obs.append({"feature_set": s, "target": tg, **(f or {"b": np.nan})})
obs = pd.DataFrame(obs)
obs.to_csv(results_dir / "ode_fit_observed.csv", index=False)
obs.loc[obs.target == "balanced accuracy"].set_index("feature_set").round(2)


# ## Well-level bootstrap of the fitted parameters (paired across feature sets)

# In[ ]:


B = 1000
rng = np.random.default_rng(42)
n_c = {c: curves[sets[0]][c].shape[0] for c in TRI}
boot = []
for bi in range(B):
    idx = {c: rng.integers(0, n_c[c], n_c[c]) for c in TRI}          # the same wells for every feature set
    for s in sets:
        for tg in targets:
            f = fit(target_curve(curves[s], tg, idx))
            boot.append({"boot": bi, "feature_set": s, "target": tg, **(f or {})})
boot = pd.DataFrame(boot)
boot.to_parquet(results_dir / "ode_fit_bootstrap.parquet")
fail = boot.groupby(["feature_set", "target"]).b.apply(lambda s: s.isna().mean()).unstack("target").round(3)
bound = boot.groupby(["feature_set", "target"]).at_bound.apply(lambda s: s.fillna(False).mean()).unstack("target").round(3)
print("share of bootstrap fits that failed:"); print(fail); print("share that hit a parameter bound:"); print(bound)


# ## Summary: onset (slope shift), steepest rise and 90% time per feature set

# In[ ]:


def ci(s):
    s = s.dropna()
    return pd.Series({"median": s.median(), "ci_low": s.quantile(0.025), "ci_high": s.quantile(0.975), "n_fits": len(s)})
metrics = ["t_knee", "t_mid", "t_90", "max_slope", "b", "K"]
rows = []
for (s, tg), g in boot.groupby(["feature_set", "target"]):
    o = obs.loc[(obs.feature_set == s) & (obs.target == tg)].iloc[0]
    for m in metrics:
        c = ci(g[m]); rows.append({"feature_set": s, "target": tg, "metric": m, "observed": o[m], **c.to_dict(), "fit_r2": o["r2"]})
summary = pd.DataFrame(rows)
summary.to_csv(results_dir / "ode_fit_summary.csv", index=False)
summary.loc[(summary.target == "balanced accuracy") & summary.metric.isin(["t_knee", "t_mid", "t_90"])].pivot(index="feature_set", columns="metric", values="observed").round(2)


# ## Paired differences in timing, HCI minus SYTOX (hours; negative = HCI earlier)

# In[ ]:


COMPARISONS = {"1a nuclei profile: HCI vs SYTOX": ("hci_nuclei", "sytox_nuclei"),
               "1b intensity only: HCI vs SYTOX": ("hci_intensity", "sytox_intensity"),
               "1c nuclei profile: NucleoLive vs SYTOX": ("nucleolive_nuclei", "sytox_nuclei"),
               "1d intensity only: NucleoLive vs SYTOX": ("nucleolive_intensity", "sytox_intensity")}
rows = []
for name, (a, bset) in COMPARISONS.items():
    for tg in targets:
        ba_ = boot.loc[(boot.feature_set == a) & (boot.target == tg)].set_index("boot")
        bb_ = boot.loc[(boot.feature_set == bset) & (boot.target == tg)].set_index("boot")
        oa = obs.loc[(obs.feature_set == a) & (obs.target == tg)].iloc[0]; ob = obs.loc[(obs.feature_set == bset) & (obs.target == tg)].iloc[0]
        for m in ("t_knee", "t_mid", "t_90"):
            diff = (ba_[m] - bb_[m]).dropna()
            rows.append({"comparison": name, "target": tg, "metric": m, "method_a": a, "method_b": bset, "observed_diff_hours": oa[m] - ob[m],
                         "ci_low": diff.quantile(0.025), "ci_high": diff.quantile(0.975), "share_a_earlier": float((diff < 0).mean()), "n_pairs": len(diff)})
timing = pd.DataFrame(rows)
timing.to_csv(results_dir / "ode_timing_differences.csv", index=False)
timing.loc[(timing.target == "balanced accuracy") & (timing.metric == "t_knee")].round(2).set_index("comparison")


# ## Reading these results
# * **The ODE solution is exact**: the closed-form logistic matches a numerical solve of the ODE to 1e-9.
# * **Observed onset (slope shift, `t_knee`) of the balanced-accuracy curve, hours:** HCI nuclei 3.6, NucleoLive nuclei 4.3, HCI intensity 8.5, SYTOX intensity 10.8, SYTOX nuclei 11.9; the NucleoLive intensity fit gives -0.8 (before the first frame). Time of 90% of the rise (`t_90`): HCI nuclei 11.2 h, SYTOX nuclei 13.9 h, HCI intensity 13.7 h, SYTOX intensity 36.8 h.
# * **Baselines differ and matter.** The fitted starting accuracy `b` is 0.62 for HCI and SYTOX nuclei, 0.72 for HCI intensity but 0.38 for SYTOX intensity, consistent with the t = 1 offset in notebook 0. HCI intensity starts high and rises little (K - b = 0.14); SYTOX intensity starts at chance and rises a lot (K - b = 0.48) but late. "Earlier" for HCI is partly "already high at the start".
# * **HCI minus SYTOX in onset (`t_knee`), paired well bootstrap:** nuclei profile -8.3 h (95% CI -9.5 to +5.0; HCI earlier in 93% of resamples); intensity only -2.2 h (-29.6 to +36.4; 74%); NucleoLive vs SYTOX nuclei -7.6 h (-10.1 to +4.7; 93%); NucleoLive vs SYTOX intensity -11.6 h (-20.0 to +31.9; 81%). Every interval includes 0 at its upper end: the direction is consistent but the timing difference is not established by this fit.
# * **Fit quality limits the claim.** R² of the fit to the observed curve is 0.77-0.83 for SYTOX nuclei, SYTOX intensity and HCI nuclei, 0.50 for HCI intensity, 0.32 for NucleoLive nuclei and 0.11 for NucleoLive intensity (these two do not follow a single rise: the curve peaks near 6-16 h and falls). Treat the NucleoLive timings as descriptive. Notebook 4 refits per well with a state-space model, which handles the noise and per-well variation better than a fit to the class-mean curve.
# * **Limits.** Time is nominal; the logistic form cannot represent a decline after the peak; the curve is itself a model output and inherits the plate-column confound.
