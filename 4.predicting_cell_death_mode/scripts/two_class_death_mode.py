"""Pyroptosis against apoptosis only, where the plate confound is symmetric.

Why this exists. The three-class result includes the control class, and DMSO
is the only condition whose wells are scattered across the plate rather than
placed in an adjacent block. per_class_recall.py shows what that does: the
blocked classes are classified at 83 to 100 percent at timepoint 1, before
any drug could act, while the scattered control class sits at 0.375.

That asymmetry also reaches the grouping floor, because the floor is
estimated by moving labels between treatments, and one of those labels
belongs to a differently-laid-out condition. So the three-class gain above
floor is measured against a floor the scattered class distorts.

Dropping control removes the asymmetry. Pyroptosis and apoptosis are both
in adjacent blocks, so plate position helps each equally and whatever it
contributes cancels in the comparison. It is also the question the
hypothesis actually asks: can a readout tell one death mode from another?

The answer changes a claim. In the three-class setup SYTOX scores BELOW its
own floor early, which reads as "SYTOX carries no death-mode information".
Here it scores above it, by less than HCI does. So the supported claim is
that SYTOX carries LESS early information than HCI, not none.

Run:
    python 4.predicting_cell_death_mode/scripts/two_class_death_mode.py
"""

# Notebooks have no __file__, scripts do, and both need the repo root on
# sys.path before anything in utils can be imported. Walking up to the
# directory that holds utils/config.py answers for both, and does not care
# where Jupyter was started from.
import sys
from pathlib import Path


def _repo_root() -> Path:
    start = Path(globals().get("__file__", "notebook")).resolve()
    for candidate in (start, *start.parents, *Path.cwd().resolve().parents):
        if (candidate / "utils" / "config.py").is_file():
            return candidate
    raise RuntimeError(
        "could not find the repository root: no parent of "
        f"{start} or {Path.cwd()} holds utils/config.py"
    )


sys.path.insert(0, str(_repo_root()))

# This script runs its analysis at module level, so importing it would run
# that analysis AND overwrite its results file. That happened once:
# measure_floor_noise.py imported two_class_death_mode for its data and
# silently replaced two_class_death_mode.parquet with a smoke run. Refuse
# the import rather than let it happen quietly again.
if __name__ != "__main__":
    raise ImportError(
        "two_class_death_mode is a script, not a module: it runs its analysis and writes "
        "its results file at import time. Import what you need from utils, "
        "or run this script as a subprocess."
    )

import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path("/home/lippincm/4TB_A/pyroptosis_live-cell_timelapse_analysis")
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/"4.predicting_cell_death_mode"/"scripts"))
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import balanced_accuracy_score
from utils.models import build_model
from test_plate_position import shuffle_labels_by_block
from utils.config import load_config, narrowed_timepoints
from utils.results import describe_path, resolve_output, write_results
from utils.data_loading import (TREATMENT_COLUMNS, aggregate_fovs, drop_degenerate_features,
    feature_columns, feature_sets, list_columns, load_profiles)
from utils.labels import add_treatment_columns

config = load_config()
cols = list_columns(config, "normalized"); feats = feature_columns(cols)
meta = [c for c in TREATMENT_COLUMNS if c in cols]
f = add_treatment_columns(load_profiles(config, profile="normalized", columns=feats+meta, apply_window=True))
f, feats = drop_degenerate_features(f, feats)
wl = add_treatment_columns(aggregate_fovs(f, feats))
lab = wl.loc[wl["Metadata_death_mode"].isin(["pyroptosis","apoptosis"])]
sets = feature_sets(config, feats)
print(f"{lab.Metadata_Well.nunique()} wells, 2 classes, both in adjacent blocks")

def score(fr, fl):
    X=fr[fl].to_numpy(float); y=fr["Metadata_death_mode"].to_numpy(); g=fr["Metadata_Well"].to_numpy()
    p=np.empty_like(y)
    for a,b in LeaveOneGroupOut().split(X,y,g):
        m=build_model(0); m.fit(X[a],y[a]); p[b]=m.predict(X[b])
    return float(balanced_accuracy_score(y,p))

import argparse
_ap = argparse.ArgumentParser(description=__doc__)
_ap.add_argument("--max-timepoint", type=int, default=None,
                 help="Narrow to this timepoint; the configured window "
                      "still applies and bounds it. Default is the window.")
_ap.add_argument(
    "--output",
    default=None,
    help=(
        "Where to write the results. Use it to keep an "
        "exploratory run from overwriting the published file, "
        "which has happened twice. Default is the canonical path."
    ),
)
_ap.add_argument("--time-step", type=int, default=8)
_ap.add_argument("--early-until", type=int, default=100,
                 help="Timepoints below this count as the early window. "
                      "This is an analysis boundary, not the data window.")
_ap.add_argument("--block-shuffles", type=int, default=15)
# parse_known_args, not parse_args: this module is imported by
# measure_floor_noise.py, and a module-level parser that rejects unknown
# arguments makes the module unusable from any script with flags of its own.
_args = _ap.parse_known_args()[0]
times = narrowed_timepoints(config.window, lab.Metadata_Time.unique(),
                            _args.max_timepoint, _args.time_step)
rows=[]
for t in times:
    at = lab.loc[lab.Metadata_Time==t]
    shuf = [shuffle_labels_by_block(at, 100+r) for r in range(_args.block_shuffles)]
    for name in ["hci","single_marker"]:
        fl = sets[name]
        rows.append({"t":int(t),"set":name,"acc":score(at,fl),
                     "floor":float(np.mean([score(s,fl) for s in shuf]))})
d=pd.DataFrame(rows); d["gain"]=d.acc-d.floor
for w,lbl in [(d[d.t<_args.early_until],f"early (<{_args.early_until})"),
              (d[d.t>=_args.early_until],f"late (>={_args.early_until})")]:
    print(f"\n{lbl}  n={w.t.nunique()} timepoints")
    for name in ["hci","single_marker"]:
        s=w[w["set"]==name]
        print(f"  {name:<16} acc {s.acc.mean():.3f}  floor {s.floor.mean():.3f}  gain {s.gain.mean():+.3f}")
from scipy import stats
e=d[d.t<_args.early_until].pivot_table(index="t",columns="set",values="gain")
diff=e["hci"]-e["single_marker"]
print(f"\nearly HCI-SYTOX gain difference: {diff.mean():+.3f}, HCI larger in {(diff>0).mean():.0%}, p={stats.wilcoxon(diff,alternative='greater').pvalue:.4f}")

_out = write_results(
    d.assign(early=d.t < _args.early_until),
    resolve_output(_args.output, Path(__file__).resolve().parents[1] / "results" / "two_class_death_mode.parquet"),
    config.window,
    {
        "max_timepoint": _args.max_timepoint,
        "time_step": _args.time_step,
        "early_until": _args.early_until,
        "block_shuffles": _args.block_shuffles,
        "n_timepoints": len(times),
        "classes": "pyroptosis_vs_apoptosis",
        "profile": "normalized",
    },
)
print(f"\nWrote {describe_path(_out)}")
