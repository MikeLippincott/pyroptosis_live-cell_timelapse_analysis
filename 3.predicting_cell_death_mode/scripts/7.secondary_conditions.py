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
from utils.modeling import make_model, load_wells
from utils.profiles import apply_window, load_window

module = root_dir / "3.predicting_cell_death_mode"
results_dir = module / "results"
w = apply_window(load_wells(root_dir), load_window(root_dir))
meta = pd.read_parquet(root_dir / "data/interim/well_metadata.parquet")
fs = pd.read_csv(results_dir / "feature_sets.csv")
_CACHE = ['secondary_condition_predictions.parquet', 'secondary_condition_summary.csv']
if all((results_dir / f).is_file() for f in _CACHE):
    print('Using cached 7.secondary_conditions results in', results_dir)
    sys.exit(0)
SETS = {s: g.feature.tolist() for s, g in fs.groupby("feature_set")}

TRI = ["apoptosis", "control", "pyroptosis"]
prim = w.loc[w.role.eq("primary") & w.treatment_class.isin(TRI)]
sec = w.loc[w.role == "secondary"]
p_wells = sorted(prim.Metadata_Well.unique())
s_wells = sorted(sec.Metadata_Well.unique())
y_p = prim.drop_duplicates("Metadata_Well").set_index("Metadata_Well").loc[p_wells, "treatment_class"].map({c: i for i, c in enumerate(TRI)}).to_numpy()
times = list(range(1, int(prim.Metadata_Time.max()) + 1, 2))
print(f"{len(p_wells)} primary wells, {len(s_wells)} held-out secondary wells, {len(times)} timepoints")

p_by_t = {t: g.set_index("Metadata_Well").loc[p_wells] for t, g in prim.loc[prim.Metadata_Time.isin(times)].groupby("Metadata_Time")}
s_by_t = {t: g.set_index("Metadata_Well").loc[s_wells] for t, g in sec.loc[sec.Metadata_Time.isin(times)].groupby("Metadata_Time")}

def score_one(s, t):
    warnings.simplefilter("ignore")
    cols = SETS[s]
    m = make_model().fit(p_by_t[t][cols].to_numpy(float), y_p)
    proba = m.predict_proba(s_by_t[t][cols].to_numpy(float))
    return pd.DataFrame({
        "feature_set": s, "time": t, "well": s_wells,
        "p_apoptosis": proba[:, 0], "p_control": proba[:, 1], "p_pyroptosis": proba[:, 2],
        "predicted": [TRI[i] for i in proba.argmax(1)],
    })

out = Parallel(n_jobs=28, batch_size=8)(delayed(score_one)(s, t) for s in SETS for t in times)
pred_sec = pd.concat(out, ignore_index=True).merge(
    meta[["Metadata_Well", "treatment", "dose", "condition", "plate_col"]].rename(columns={"Metadata_Well": "well"}),
    on="well",
)
pred_sec["hours"] = (pred_sec["time"] - 1) / 6.0
pred_sec["window"] = pd.cut(pred_sec["time"], [0, 36, 96, 192, 288], labels=["0-6 h", "6-16 h", "16-32 h", "32-48 h"])
pred_sec.to_parquet(results_dir / "secondary_condition_predictions.parquet")

summary = (
    pred_sec.groupby(["feature_set", "treatment", "window"], observed=True)[["p_apoptosis", "p_control", "p_pyroptosis"]]
    .mean()
    .reset_index()
)
for c in TRI:
    share = pred_sec.assign(hit=(pred_sec.predicted == c).astype(float)).groupby(["feature_set", "treatment", "window"], observed=True)["hit"].mean().rename(f"share_{c}").reset_index()
    summary = summary.merge(share, on=["feature_set", "treatment", "window"])
summary.to_csv(results_dir / "secondary_condition_summary.csv", index=False)
summary.loc[summary.feature_set.isin(["hci_nuclei", "sytox_nuclei", "hci_intensity", "sytox_intensity"])].pivot_table(
    index=["feature_set", "treatment"], columns="window", values=["p_apoptosis", "p_control", "p_pyroptosis"], observed=True
).round(2)
