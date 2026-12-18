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

module = root_dir / "3.predicting_cell_death_mode"
results_dir = module / "results"
window = load_window(root_dir)
w = apply_window(load_wells(root_dir), window)
man = pd.read_parquet(root_dir / "data/interim/feature_manifest.parquet")
man = man.loc[~man.id_like & ~man.non_finite & man.feature.isin(w.columns)]
sets_table = pd.read_csv(results_dir / "feature_sets.csv")
_CACHE = ['baseline_adjusted_balanced_accuracy.csv', 'pooled_time_model.csv']
if all((results_dir / f).is_file() for f in _CACHE):
    print('Using cached 6.baseline_shape_and_time results in', results_dir)
    sys.exit(0)
SETS = {s: g.feature.tolist() for s, g in sets_table.groupby("feature_set")}
nuc = man.loc[man.compartment == "Nuclei"]
SETS["shape_only"] = nuc.loc[nuc.category == "AreaShape", "feature"].tolist()
SETS = {s: SETS[s] for s in ("hci_nuclei", "sytox_nuclei", "hci_intensity", "sytox_intensity", "shape_only")}
assert all(f in w.columns for fs in SETS.values() for f in fs)
print({s: len(f) for s, f in SETS.items()})

TRI = ["apoptosis", "control", "pyroptosis"]
d = w.loc[w.role.eq("primary") & w.treatment_class.isin(TRI)]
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

def table(frame):
    return {t: g.sort_values("Metadata_Well").set_index("Metadata_Well").loc[wells] for t, g in frame.groupby("Metadata_Time")}

REPR = {"absolute": table(d), "delta": table(d_delta)}
jobs = [(rep, s, t) for rep in REPR for s in SETS for t in times if not (rep == "delta" and s == "shape_only")]

def task(X):
    warnings.simplefilter("ignore")
    return cv_well_scores(X, y, folds, 3)

out = Parallel(n_jobs=30, batch_size=4)(delayed(task)(REPR[rep][t][SETS[s]].to_numpy(float)) for rep, s, t in jobs)
rows = []
for (rep, s, t), (c, p, bad) in zip(jobs, out):
    rows.append({"representation": rep, "feature_set": s, "time": t,
                 "balanced_accuracy": balanced_accuracy_from_correct(c, y), "n_nonconverged_fits": bad})
per_time = pd.DataFrame(rows)
per_time.to_csv(results_dir / "baseline_adjusted_balanced_accuracy.csv", index=False)
per_time["part"] = pd.cut(per_time.time, [0, 36, 96, 192, 288], labels=["0-6 h", "6-16 h", "16-32 h", "32-48 h"])
print("t = 1:"); print(per_time.loc[per_time.time == 1].pivot(index="feature_set", columns="representation", values="balanced_accuracy").round(2))
per_time.groupby(["representation", "feature_set", "part"], observed=True).balanced_accuracy.mean().unstack("part").round(2)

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
piv = pooled.pivot(index="model", columns="part", values="balanced_accuracy").round(2)
piv[[c for c in ["0-6 h", "6-16 h", "16-32 h", "32-48 h", "all"] if c in piv.columns]]
