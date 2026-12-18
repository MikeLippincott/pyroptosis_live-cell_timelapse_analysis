import os, sys, time, warnings
os.environ["JAX_PLATFORMS"] = "cpu"
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import jax, jax.numpy as jnp, jax.random as jr
import numpyro, numpyro.distributions as dist
from numpyro.diagnostics import summary
from numpyro.infer import MCMC, NUTS
from nas_path_package.core import init_notebook

numpyro.set_host_device_count(4)
root_dir, in_notebook = init_notebook()
sys.path.insert(0, str(root_dir))
results_dir = root_dir / "3.predicting_cell_death_mode/results"
raw = pd.read_csv(root_dir / "3.compare_sytox_to_CL/results/feature_over_time_wells.csv")
raw = raw.loc[raw.treatment_class.isin(["apoptosis", "pyroptosis"])]
CLASSES = ["apoptosis", "pyroptosis"]
keep = np.arange(1, 289, 2)                                   # every 2nd frame: 20 min spacing, 144 frames
raw = raw.loc[raw.Metadata_Time.isin(keep)]
print(raw.groupby("treatment_class").Metadata_Well.nunique().to_dict(), "wells;", raw.Metadata_Time.nunique(), "frames")

N_WARMUP, N_DRAWS, N_CHAINS = 500, 500, 4

def model(h, Y, cls, ar=False):
    n_w = Y.shape[1]
    mu_tau = numpyro.sample("mu_tau", dist.Normal(20.0, 15.0).expand([2]))
    sd_tau = numpyro.sample("sd_tau", dist.HalfNormal(5.0))
    mu_lr = numpyro.sample("mu_lr", dist.Normal(jnp.log(0.5), 1.0).expand([2]))
    sd_lr = numpyro.sample("sd_lr", dist.HalfNormal(0.5))
    mu_A = numpyro.sample("mu_A", dist.Normal(0.0, 3.0).expand([2]))
    sd_A = numpyro.sample("sd_A", dist.HalfNormal(2.0))
    s = numpyro.sample("s", dist.HalfNormal(1.0))
    with numpyro.plate("wells", n_w):
        tau = numpyro.sample("tau", dist.Normal(mu_tau[cls], sd_tau))
        r = jnp.exp(numpyro.sample("lr", dist.Normal(mu_lr[cls], sd_lr)))
        A = numpyro.sample("A", dist.Normal(mu_A[cls], sd_A))
    mean = A[None] * (jax.nn.sigmoid(r[None] * (h[:, None] - tau[None])) - jax.nn.sigmoid(-r[None] * tau[None]))
    numpyro.deterministic("onset", tau - jnp.log(2.0 + jnp.sqrt(3.0)) / r)
    if ar:
        phi = numpyro.sample("phi", dist.Uniform(0.0, 0.99))
        resid = Y - mean
        # conditional AR(1): the first residual has the stationary variance
        numpyro.sample("y0", dist.Normal(0.0, s / jnp.sqrt(1 - phi ** 2)), obs=resid[0])
        numpyro.sample("y", dist.Normal(phi * resid[:-1], s), obs=resid[1:])
    else:
        numpyro.sample("y", dist.Normal(mean, s), obs=Y)

def fit(h, Y, cls, ar, seed):
    mcmc = MCMC(NUTS(model, init_strategy=numpyro.infer.init_to_median), num_warmup=N_WARMUP, num_samples=N_DRAWS,
                num_chains=N_CHAINS, chain_method="parallel", progress_bar=False)
    mcmc.run(jr.PRNGKey(seed), jnp.asarray(h), jnp.asarray(Y), jnp.asarray(cls), ar=ar, extra_fields=("diverging",))
    return mcmc

combos = raw[["measure", "channel"]].drop_duplicates().sort_values(["measure", "channel"]).values.tolist()
draws, well_rows, diag_rows, ppc_rows = [], [], [], []
t0 = time.time()
for k, (measure, channel) in enumerate(combos):
    g = raw.loc[(raw.measure == measure) & (raw.channel == channel)]
    wide = g.pivot(index="Metadata_Time", columns="Metadata_Well", values="delta").sort_index()
    cls_of = g.drop_duplicates("Metadata_Well").set_index("Metadata_Well").treatment_class
    wells = wide.columns.tolist()
    cls = np.array([CLASSES.index(cls_of[w]) for w in wells])
    scale = float(np.nanstd(wide.to_numpy()))
    Y = (wide.to_numpy() / scale).astype(np.float32)
    h = ((wide.index.to_numpy() - 1) * 10 / 60).astype(np.float32)
    for ar in (False, True):
        mcmc = fit(h, Y, cls, ar, seed=100 * k + int(ar))
        smp = mcmc.get_samples(); chains = mcmc.get_samples(group_by_chain=True)
        sm = summary({n: v for n, v in chains.items() if n != "onset"}, group_by_chain=True)
        div = int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum())
        noise = "correlated" if ar else "white"
        diag_rows.append({"measure": measure, "channel": channel, "noise": noise, "max_rhat": max(float(np.max(v["r_hat"])) for v in sm.values()),
                          "min_ess": min(float(np.min(v["n_eff"])) for v in sm.values()), "divergences": div,
                          "phi_median": float(np.median(smp["phi"])) if ar else np.nan})
        for c, name in enumerate(CLASSES):
            ws = np.flatnonzero(cls == c)
            draws.append(pd.DataFrame({"measure": measure, "channel": channel, "noise": noise, "treatment_class": name,
                                       "draw": np.arange(len(smp["mu_tau"])), "class_half_max_h": np.asarray(smp["mu_tau"])[:, c],
                                       "class_onset_h": np.asarray(smp["onset"])[:, ws].mean(1),
                                       "class_amplitude": np.asarray(smp["mu_A"])[:, c] * scale}))
        for j, w in enumerate(wells):
            on = np.asarray(smp["onset"])[:, j]
            well_rows.append({"measure": measure, "channel": channel, "noise": noise, "well": w, "treatment_class": cls_of[w],
                              "onset_median": np.median(on), "onset_lo": np.percentile(on, 2.5), "onset_hi": np.percentile(on, 97.5)})
        # posterior predictive check: replicate each well's curve and compare with the observed one
        tau, r, A, s_ = (np.asarray(smp[n]) for n in ("tau", "lr", "A", "s"))
        r = np.exp(r)
        mean = A[:, None, :] * (1 / (1 + np.exp(-r[:, None, :] * (h[None, :, None] - tau[:, None, :]))) - 1 / (1 + np.exp(r * tau))[:, None, :])
        rng = np.random.default_rng(7)
        rep = mean + rng.normal(0, 1, mean.shape) * s_[:, None, None]
        lo, hi = np.percentile(rep, [2.5, 97.5], axis=0); med = np.median(mean, axis=0)
        for j, w in enumerate(wells):
            ppc_rows.append(pd.DataFrame({"measure": measure, "channel": channel, "noise": noise, "well": w, "treatment_class": cls_of[w],
                                          "hours": h, "observed": Y[:, j], "fit": med[:, j], "pred_lo": lo[:, j], "pred_hi": hi[:, j]}))
    print(f"{k + 1}/{len(combos)} {measure} {channel}: {(time.time() - t0) / 60:.1f} min", flush=True)
draws = pd.concat(draws, ignore_index=True); wells_post = pd.DataFrame(well_rows)
diag = pd.DataFrame(diag_rows); ppc = pd.concat(ppc_rows, ignore_index=True)
draws.to_parquet(results_dir / "hierarchical_class_draws.parquet")
wells_post.to_csv(results_dir / "hierarchical_well_onsets.csv", index=False)
diag.to_csv(results_dir / "hierarchical_diagnostics.csv", index=False)
ppc.to_csv(results_dir / "hierarchical_ppc_curves.csv", index=False)
print(f"{len(diag)} fits; max R-hat {diag.max_rhat.max():.3f}; min ESS {diag.min_ess.min():.0f}; fits with divergences {int((diag.divergences > 0).sum())}")
diag.round(3)

inside = ((ppc.observed >= ppc.pred_lo) & (ppc.observed <= ppc.pred_hi))
ss = lambda d: 1 - ((d.observed - d.fit) ** 2).sum() / ((d.observed - d.observed.mean()) ** 2).sum()
check = (ppc.assign(inside=inside).groupby(["measure", "channel", "noise"]).apply(lambda d: pd.Series({"coverage_95": d.inside.mean(), "r2_median_curve": ss(d)}), include_groups=False)
         .reset_index())
check.to_csv(results_dir / "hierarchical_ppc_summary.csv", index=False)
check.pivot(index=["measure", "channel"], columns="noise", values=["coverage_95", "r2_median_curve"]).round(2)

rng = np.random.default_rng(42)
rows = []
for (measure, noise, cls_name), g in draws.groupby(["measure", "noise", "treatment_class"]):
    syt = rng.permutation(g.loc[g.channel == "SYTOXGreen", "class_onset_h"].to_numpy())
    for ch in ("CL488", "CL640", "NucleoLive"):
        a = rng.permutation(g.loc[g.channel == ch, "class_onset_h"].to_numpy())
        d = a - syt
        rows.append({"measure": measure, "noise": noise, "treatment_class": cls_name, "hci_channel": ch, "median_diff_h": np.median(d),
                     "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5), "p_hci_earlier": float((d < 0).mean()),
                     "hci_onset_median": np.median(a), "sytox_onset_median": np.median(syt)})
diff = pd.DataFrame(rows)
diff = diff.merge(diag[["measure", "channel", "noise", "max_rhat", "min_ess"]].rename(columns={"channel": "hci_channel", "max_rhat": "hci_max_rhat", "min_ess": "hci_min_ess"}),
                  on=["measure", "noise", "hci_channel"])
diff = diff.merge(check.rename(columns={"channel": "hci_channel", "coverage_95": "hci_coverage_95", "r2_median_curve": "hci_r2"}), on=["measure", "noise", "hci_channel"])
diff.to_csv(results_dir / "hierarchical_hci_minus_sytox.csv", index=False)
diff.loc[diff.noise == "white"].round(2).set_index(["measure", "treatment_class", "hci_channel"])[["hci_onset_median", "sytox_onset_median", "median_diff_h", "lo", "hi", "p_hci_earlier", "hci_r2"]]

cmp = diff.pivot_table(index=["measure", "treatment_class", "hci_channel"], columns="noise", values=["median_diff_h", "lo", "hi"]).round(1)
cmp["sign_agrees"] = np.sign(cmp[("median_diff_h", "white")]) == np.sign(cmp[("median_diff_h", "correlated")])
print(f"sign of the HCI-minus-SYTOX difference agrees between noise models in {int(cmp.sign_agrees.sum())} of {len(cmp)} comparisons")
cmp

# Gate fixed before reading the comparisons: a fit is usable if max R-hat < 1.05, min effective sample size > 200 and the
# median curve explains at least half the variance (R^2 >= 0.5). A comparison is usable only if both stains pass.
fit_ok = diag.merge(check, on=["measure", "channel", "noise"])
fit_ok["usable"] = (fit_ok.max_rhat < 1.05) & (fit_ok.min_ess > 200) & (fit_ok.r2_median_curve >= 0.5)
fit_ok.to_csv(results_dir / "hierarchical_fit_gate.csv", index=False)
ok = fit_ok.set_index(["measure", "channel", "noise"]).usable
diff["usable"] = [bool(ok[(r.measure, r.hci_channel, r.noise)] and ok[(r.measure, "SYTOXGreen", r.noise)]) for r in diff.itertuples()]
diff.to_csv(results_dir / "hierarchical_hci_minus_sytox.csv", index=False)
print(f"usable fits: white {int(fit_ok.loc[fit_ok.noise == 'white', 'usable'].sum())} of 12, correlated {int(fit_ok.loc[fit_ok.noise == 'correlated', 'usable'].sum())} of 12")
print(f"usable HCI-minus-SYTOX comparisons: white {int(diff.loc[diff.noise == 'white', 'usable'].sum())} of {int((diff.noise == 'white').sum())}, correlated {int(diff.loc[diff.noise == 'correlated', 'usable'].sum())} of {int((diff.noise == 'correlated').sum())}")
u = diff.loc[diff.usable].pivot_table(index=["measure", "treatment_class", "hci_channel"], columns="noise", values=["median_diff_h", "lo", "hi", "p_hci_earlier"]).round(2)
u
