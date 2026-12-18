import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
os.environ["JAX_PLATFORMS"] = "cpu"
import sys, itertools, time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from nas_path_package.core import init_notebook, nas_path_check

root_dir, in_notebook = init_notebook()
data_dir = nas_path_check(root_dir, nas_name="bandicoot")
sys.path.insert(0, str(root_dir))
results_dir = root_dir / "3.predicting_cell_death_mode/results"
pred = pd.read_parquet(results_dir / "well_predictions.parquet")
design = pd.read_csv(results_dir / "well_design.csv")
_CACHE = ['dynestyx_diagnostics.csv', 'dynestyx_draws.parquet', 'dynestyx_curves.csv', 'dynestyx_well_posteriors.csv', 'dynestyx_group_timing.csv', 'dynestyx_paired_timing.csv', 'dynestyx_process_noise.csv']
if all((results_dir / f).is_file() for f in _CACHE):
    print('Using cached 4.bayesian_response_curve_dynestyx results in', results_dir)
    sys.exit(0)
pred["p_true"] = np.select([pred.true == c for c in ("apoptosis", "control", "pyroptosis")], [pred.p_apoptosis, pred.p_control, pred.p_pyroptosis])
treated = design.loc[design.treatment_class.isin(["apoptosis", "pyroptosis"]), ["Metadata_Well", "treatment_class"]].rename(columns={"Metadata_Well": "well"})
sets = list(pred.feature_set.unique())
keep_times = np.arange(1, 289, 6)                                  # hourly (48 observations over 48 h)
hours = (keep_times - 1) / 6.0
signal = {(s, w): g.set_index("time").loc[keep_times, "p_true"].to_numpy()
          for (s, w), g in pred.loc[pred.well.isin(treated.well) & pred.time.isin(keep_times)].groupby(["feature_set", "well"])}
print(len(signal), "signals (feature sets x treated wells), each", len(keep_times), "observations")

N_WARMUP, N_DRAWS, N_CHAINS = 300, 300, 2
GRID_H = np.arange(0, 48, 1.0)

def fit_group(feature_set, treatment_class, kind, wells, Y, t, seed, attempts=2):
    err = None
    for a in range(attempts):
        try:
            return _fit_group(feature_set, treatment_class, kind, wells, Y, t, seed + 100_000 * a)
        except Exception as e:
            err = repr(e)[:250]
    return {"feature_set": feature_set, "treatment_class": treatment_class, "model": kind, "failed": err}

def _fit_group(feature_set, treatment_class, kind, wells, Y, t, seed):
    import warnings; warnings.filterwarnings("ignore")
    import diffrax, equinox as eqx
    import jax; jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp, jax.random as jr, numpyro, numpyro.distributions as dist
    from numpyro.diagnostics import effective_sample_size, split_gelman_rubin
    from numpyro.infer import MCMC, NUTS
    import dynestyx as dsx
    from dynestyx import ContinuousTimeStateEvolution, DynamicalModel, LinearGaussianObservation, Filter, ScalarDiffusion

    N = len(wells)

    class LogisticDrift(eqx.Module):
        r: jax.Array
        base: jax.Array
        plateau: jax.Array

        def __call__(self, x, u, tt):
            return self.r * (x - self.base) * (1.0 - (x - self.base) / jnp.maximum(self.plateau - self.base, 1e-4))

    def model(obs_times=None, obs_values=None):
        base = numpyro.sample("b", dist.Beta(2.5, 5.0))
        gap = numpyro.sample("gap", dist.Beta(2.0, 2.0))
        plateau = numpyro.deterministic("K", base + (1.0 - base) * gap)
        r = numpyro.sample("r", dist.LogNormal(jnp.log(0.35), 0.5))
        mu_t_mid = numpyro.sample("mu_t_mid", dist.Normal(15.0, 10.0))
        tau_t_mid = numpyro.sample("tau_t_mid", dist.HalfNormal(5.0))
        sigma = numpyro.sample("sigma", dist.HalfNormal(0.15))
        sigma_w = numpyro.sample("sigma_w", dist.HalfNormal(0.05)) if kind == "sde" else None

        with dsx.plate("wells", N):
            z_t = numpyro.sample("z_t", dist.Normal(0.0, 1.0))
            t_mid = numpyro.deterministic("t_mid", mu_t_mid + tau_t_mid * z_t)
            r_v = r * jnp.ones((N,))
            b_v = base * jnp.ones((N,))
            p_v = plateau * jnp.ones((N,))
            drift = LogisticDrift(r=r_v, base=b_v, plateau=p_v)
            if kind == "sde":
                evolution = ContinuousTimeStateEvolution(drift=drift, diffusion=ScalarDiffusion(sigma_w, bm_dim=1))
            else:
                evolution = ContinuousTimeStateEvolution(drift=drift)
            x0 = b_v + (p_v - b_v) * jax.nn.sigmoid(-r_v * t_mid)
            dyn = DynamicalModel(
                initial_condition=dist.MultivariateNormal(jnp.expand_dims(x0, -1), 1e-6 * jnp.eye(1)),
                state_evolution=evolution,
                observation_model=LinearGaussianObservation(H=jnp.array([[1.0]]), R=(sigma ** 2 + 1e-8) * jnp.eye(1)),
            )
            return dsx.sample("f", dyn, obs_times=obs_times, obs_values=obs_values)

    t0 = time.time()
    cfg = dsx.configs.ContinuousTimeEKFConfig(
        warn=False,
        diffeqsolve_dt0=0.25,
        diffeqsolve_kwargs={"solver": diffrax.Heun(), "stepsize_controller": diffrax.ConstantStepSize()},
    )
    with Filter(filter_config=cfg):
        mcmc = MCMC(
            NUTS(model, init_strategy=numpyro.infer.init_to_median),
            num_warmup=N_WARMUP,
            num_samples=N_DRAWS,
            num_chains=N_CHAINS,
            chain_method="sequential",
            progress_bar=False,
        )
        mcmc.run(jr.PRNGKey(seed), obs_times=jnp.asarray(t), obs_values=jnp.asarray(Y[..., None]), extra_fields=("diverging",))

    s = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}
    chains = {k: np.asarray(v) for k, v in mcmc.get_samples(group_by_chain=True).items()}

    ess_vals, rhat_vals = [], []
    for k in ("b", "K", "r", "mu_t_mid", "tau_t_mid", "sigma", "sigma_w"):
        if k in chains:
            ess_vals.append(float(effective_sample_size(chains[k])))
            rhat_vals.append(float(split_gelman_rubin(chains[k])))
    tk_chains = chains["t_mid"] - np.log(2 + np.sqrt(3)) / chains["r"][:, :, None]
    for i in range(N):
        ess_vals.append(float(effective_sample_size(tk_chains[..., i])))
        rhat_vals.append(float(split_gelman_rubin(tk_chains[..., i])))

    well_results = []
    for i, w in enumerate(wells):
        draws = {
            "b": s["b"],
            "K": s["K"],
            "r": s["r"],
            "t_mid": s["t_mid"][:, i],
            "sigma": s["sigma"],
            "t_knee": s["t_mid"][:, i] - np.log(2 + np.sqrt(3)) / s["r"],
            "t_90": s["t_mid"][:, i] + np.log(9) / s["r"],
        }
        if "sigma_w" in s:
            draws["sigma_w"] = s["sigma_w"]
        curve = draws["b"][:, None] + (draws["K"] - draws["b"])[:, None] / (1 + np.exp(-draws["r"][:, None] * (GRID_H[None] - draws["t_mid"][:, None])))
        med = np.median(curve, 0)
        yg = np.interp(GRID_H, t, Y[i])
        well_results.append({
            "feature_set": feature_set, "treatment_class": treatment_class, "well": w, "model": kind,
            "draws": draws,
            "curve_lo": np.percentile(curve, 2.5, 0), "curve_med": med, "curve_hi": np.percentile(curve, 97.5, 0),
            "r2_median_curve": float(1 - np.var(yg - med) / np.var(yg)) if np.var(yg) > 0 else np.nan,
        })

    return {
        "feature_set": feature_set, "treatment_class": treatment_class, "model": kind,
        "ess_min": min(ess_vals), "rhat_max": max(rhat_vals),
        "divergences": int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum()),
        "seconds": time.time() - t0,
        "wells": well_results,
    }

jobs = []
for s in sets:
    for c, g in treated.groupby("treatment_class"):
        wl = sorted(g.well.tolist())
        Y = np.stack([signal[(s, w)] for w in wl], 0)
        for k in ("ode", "sde"):
            jobs.append((s, c, k, wl, Y))

t0 = time.time()
group_fits = Parallel(n_jobs=24, batch_size=1)(delayed(fit_group)(s, c, k, wl, Y, hours, 1000 + i) for i, (s, c, k, wl, Y) in enumerate(jobs))
failed = [f for f in group_fits if "failed" in f]
print(f"{len(failed)} group fits failed:", [(f["feature_set"], f["treatment_class"], f["model"], f["failed"]) for f in failed])
group_fits = [f for f in group_fits if "failed" not in f]
print(f"{len(group_fits)} group fits in {(time.time() - t0) / 60:.1f} min; median {np.median([f['seconds'] for f in group_fits]):.0f} s per group")

diag_rows = []
for gf in group_fits:
    r2_med = float(np.median([w["r2_median_curve"] for w in gf["wells"]]))
    diag_rows.append({
        "feature_set": gf["feature_set"], "treatment_class": gf["treatment_class"], "model": gf["model"],
        "ess_min": gf["ess_min"], "rhat_max": gf["rhat_max"], "divergences": gf["divergences"],
        "median_r2": r2_med, "seconds": gf["seconds"],
    })
diag = pd.DataFrame(diag_rows)
diag.to_csv(results_dir / "dynestyx_diagnostics.csv", index=False)
print(f"groups with ess_min < 50: {(diag.ess_min < 50).sum()} of {len(diag)}; rhat_max > 1.1: {(diag.rhat_max > 1.1).sum()}; with any divergence: {(diag.divergences > 0).sum()}")
diag.groupby(["feature_set", "model"]).agg(
    min_ess=("ess_min", "min"), max_rhat=("rhat_max", "max"),
    total_div=("divergences", "sum"), median_r2=("median_r2", "median")
).round(3)

draw_rows, curve_rows, well_rows = [], [], []
for gf in group_fits:
    for f in gf["wells"]:
        n = len(f["draws"]["t_knee"])
        draw_rows.append(pd.DataFrame({"feature_set": f["feature_set"], "well": f["well"], "model": f["model"], "draw": np.arange(n), **f["draws"]}))
        curve_rows.append(pd.DataFrame({"feature_set": f["feature_set"], "well": f["well"], "model": f["model"], "hours": GRID_H,
                                        "fit_median": f["curve_med"], "fit_lo": f["curve_lo"], "fit_hi": f["curve_hi"],
                                        "observed": np.interp(GRID_H, hours, signal[(f["feature_set"], f["well"])])}))
        r = {"feature_set": f["feature_set"], "well": f["well"], "model": f["model"],
             "ess_min": gf["ess_min"], "rhat_max": gf["rhat_max"], "divergences": gf["divergences"], "r2_median_curve": f["r2_median_curve"]}
        for k, v in f["draws"].items():
            r.update({f"{k}_median": np.median(v), f"{k}_lo": np.percentile(v, 2.5), f"{k}_hi": np.percentile(v, 97.5)})
        well_rows.append(r)

draws = pd.concat(draw_rows, ignore_index=True).merge(treated, on="well")
curves = pd.concat(curve_rows, ignore_index=True)
wells_post = pd.DataFrame(well_rows).merge(treated, on="well")
draws.to_parquet(results_dir / "dynestyx_draws.parquet")
curves.to_csv(results_dir / "dynestyx_curves.csv", index=False)
wells_post.to_csv(results_dir / "dynestyx_well_posteriors.csv", index=False)
wells_post.loc[wells_post.model == "ode"].pivot(index="well", columns="feature_set", values="t_knee_median").round(1)

rows = []
for (s, m, c), g in draws.groupby(["feature_set", "model", "treatment_class"]):
    for metric in ("t_knee", "t_mid", "t_90", "b", "K"):
        mat = g.pivot(index="draw", columns="well", values=metric).to_numpy()
        mean = mat.mean(1)
        rows.append({"feature_set": s, "model": m, "treatment_class": c, "metric": metric, "median": np.median(mean),
                     "ci_low": np.percentile(mean, 2.5), "ci_high": np.percentile(mean, 97.5)})
group_timing = pd.DataFrame(rows)
group_timing.to_csv(results_dir / "dynestyx_group_timing.csv", index=False)
group_timing.loc[(group_timing.metric == "t_knee") & (group_timing.model == "ode")].pivot(index="feature_set", columns="treatment_class", values="median").round(2)

COMPARISONS = {"1a nuclei profile: HCI vs SYTOX": ("hci_nuclei", "sytox_nuclei"),
               "1b intensity only: HCI vs SYTOX": ("hci_intensity", "sytox_intensity"),
               "1c nuclei profile: NucleoLive vs SYTOX": ("nucleolive_nuclei", "sytox_nuclei"),
               "1d intensity only: NucleoLive vs SYTOX": ("nucleolive_intensity", "sytox_intensity")}
flips = np.array(list(itertools.product([1, -1], repeat=12)), dtype=np.int8)
rng = np.random.default_rng(42)
D = draws.groupby(["feature_set", "model", "well"]).size().min()
rows = []
for m in ("ode", "sde"):
    for name, (a, b) in COMPARISONS.items():
        for metric in ("t_knee", "t_mid", "t_90", "K"):
            for grp in ("all treated", "apoptosis", "pyroptosis"):
                wl = treated.well.tolist() if grp == "all treated" else treated.loc[treated.treatment_class == grp, "well"].tolist()
                da = np.stack([rng.permutation(draws.loc[(draws.feature_set == a) & (draws.model == m) & (draws.well == w), metric].to_numpy()[:D]) for w in wl], 1)
                db = np.stack([rng.permutation(draws.loc[(draws.feature_set == b) & (draws.model == m) & (draws.well == w), metric].to_numpy()[:D]) for w in wl], 1)
                diff = (da - db).mean(1)
                per_well = np.median(da - db, 0)
                p_flip = np.nan
                if grp == "all treated":
                    null = np.abs(flips @ per_well) / 12
                    p_flip = float(np.mean(null >= abs(per_well.mean()) - 1e-12))
                rows.append({"model": m, "comparison": name, "metric": metric, "group": grp, "median_diff": np.median(diff), "ci_low": np.percentile(diff, 2.5),
                             "ci_high": np.percentile(diff, 97.5), "p_a_earlier_or_lower": float((diff < 0).mean()), "wells_a_lower": int((per_well < 0).sum()),
                             "n_wells": len(wl), "p_sign_flip_wells": p_flip})
paired = pd.DataFrame(rows)
paired.to_csv(results_dir / "dynestyx_paired_timing.csv", index=False)
paired.loc[(paired.metric == "t_knee") & (paired.group == "all treated")].round(2).set_index(["model", "comparison"])[["median_diff", "ci_low", "ci_high", "p_a_earlier_or_lower", "wells_a_lower", "p_sign_flip_wells"]]

sw = draws.loc[draws.model == "sde"].groupby("feature_set").sigma_w.agg(median="median", q05=lambda s: s.quantile(0.05), q95=lambda s: s.quantile(0.95)).round(3)
w_ode = wells_post.loc[wells_post.model == "ode"].set_index(["feature_set", "well"]); w_sde = wells_post.loc[wells_post.model == "sde"].set_index(["feature_set", "well"])
width = ((w_ode.t_knee_hi - w_ode.t_knee_lo)).groupby("feature_set").median().rename("t_knee_ci_width_ode_h").to_frame().join(
    (w_sde.t_knee_hi - w_sde.t_knee_lo).groupby("feature_set").median().rename("t_knee_ci_width_sde_h")).round(1)
sw.join(width).to_csv(results_dir / "dynestyx_process_noise.csv")
sw.join(width)
