import sys
import numpy as np
import pandas as pd
from nas_path_package.core import init_notebook

root_dir, in_notebook = init_notebook()
sys.path.insert(0, str(root_dir))
from utils.modeling import delta_from_baseline, load_wells
from utils.profiles import apply_window, load_window, minutes_since_first_frame

module = root_dir / "3.compare_sytox_to_CL"
results_dir = module / "results"
results_dir.mkdir(exist_ok=True)
window = load_window(root_dir)
w = apply_window(load_wells(root_dir), window)
man = pd.read_parquet(root_dir / "data/interim/feature_manifest.parquet")
man = man.loc[~man.id_like & (man.compartment == "Nuclei") & (man.category == "Intensity")]

CHANNELS = ["CL488", "CL640", "NucleoLive", "SYTOXGreen"]
measure = man.feature.str.split("_").str[2].str.replace(f"_?({'|'.join(CHANNELS)})$", "", regex=True)
man = man.assign(measure=measure)
shared = sorted(set.intersection(*[set(man.loc[man.channel == c, "measure"]) for c in CHANNELS]))
print("measures available in all four stains:", shared)
feature_table = man.loc[man.measure.isin(shared), ["feature", "channel", "measure"]]
feature_table.to_csv(results_dir / "compared_features.csv", index=False)
assert feature_table.groupby("measure").channel.nunique().eq(4).all()
feature_table.pivot(index="measure", columns="channel", values="feature")

d = w.loc[w.treatment_class.isin(["apoptosis", "pyroptosis", "control"])]
cols = feature_table.feature.tolist()
dd = delta_from_baseline(d, cols)
long = (
    dd.melt(id_vars=["Metadata_Well", "Metadata_Time", "treatment_class", "condition"], value_vars=cols, var_name="feature", value_name="delta")
    .merge(d.melt(id_vars=["Metadata_Well", "Metadata_Time"], value_vars=cols, var_name="feature", value_name="raw"),
           on=["Metadata_Well", "Metadata_Time", "feature"])
    .merge(feature_table, on="feature")
)
long["hours"] = minutes_since_first_frame(long.Metadata_Time) / 60
long.to_csv(results_dir / "feature_over_time_wells.csv", index=False)
cls = (long.groupby(["measure", "channel", "treatment_class", "Metadata_Time", "hours"])
       .delta.agg(mean="mean", lo="min", hi="max", n_wells="nunique" if False else "size").reset_index())
cls.to_csv(results_dir / "feature_over_time_classes.csv", index=False)
print(long.groupby("treatment_class").Metadata_Well.nunique().to_dict(), "wells per class")
cls.head()

PERSIST = 6
ctrl = cls.loc[cls.treatment_class == "control"].set_index(["measure", "channel", "Metadata_Time"])
# range of control wells, not of the control mean, so the band reflects well-to-well spread
ctrl_range = (long.loc[long.treatment_class == "control"]
              .groupby(["measure", "channel", "Metadata_Time"]).delta.agg(c_lo="min", c_hi="max"))
rows = []
for (m, ch, k), g in cls.loc[cls.treatment_class != "control"].groupby(["measure", "channel", "treatment_class"]):
    g = g.sort_values("Metadata_Time").set_index("Metadata_Time")
    cr = ctrl_range.loc[(m, ch)].reindex(g.index)
    out = ((g["mean"] < cr.c_lo) | (g["mean"] > cr.c_hi)).to_numpy()
    run = np.convolve(out, np.ones(PERSIST, int), "valid") == PERSIST
    first = np.flatnonzero(run)
    t = g.index[first[0]] if len(first) else np.nan
    rows.append({"measure": m, "channel": ch, "treatment_class": k, "first_timepoint": t,
                 "hours": (t - 1) / 6 if t == t else np.nan})
timing = pd.DataFrame(rows)
timing.to_csv(results_dir / "feature_leaves_control_range.csv", index=False)
timing.pivot_table(index=["measure", "treatment_class"], columns="channel", values="hours").round(1)
