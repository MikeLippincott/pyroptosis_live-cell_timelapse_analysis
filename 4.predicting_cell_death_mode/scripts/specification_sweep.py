"""Does the HCI advantage hold across every class set, and where does it live?

Written after held_out_specification_check.py showed that a call can be
stable to every perturbation it was tested against and still reverse under
a different class set. The main result had been tested against wells,
timepoints, plate position, window and distance metric, but never against
which classes the model may choose from.

It survives, in three of the four class sets. The fourth is the finding.

Scoring each feature set's gain above its OWN grouping floor, early only:

    class set          HCI gain   SYTOX gain   difference   p
    all three           +0.105      -0.050       +0.155    <0.001
    pyroptosis/apoptosis +0.137     +0.047       +0.090     0.011
    pyroptosis/control   +0.221     -0.065       +0.285     0.002
    apoptosis/control    +0.012     -0.014       +0.026     0.222

HCI separates pyroptosis from control with a gain of +0.221 and apoptosis
from control with +0.012. Its raw accuracy on apoptosis against control is
0.830, which looks strong until the floor is read: 0.818 of it is reachable
from replicate grouping alone.

So the early advantage is not a general sensitivity to dying cells. It is
specific to pyroptosis. Neither readout tells staurosporine-treated wells
from controls early, and everything HCI detects early is carried by the
pyroptosis signal.

That fits what the dyes report. Pyroptosis involves rapid membrane
permeabilization and swelling; early apoptosis is subtler, with blebbing
and fragmentation arriving later. It also narrows the claim from "HCI sees
death earlier" to "HCI sees pyroptosis earlier", which is both more
defensible and more specific.

Caveat on precision. The floor here averages 3 block shuffles at a
timestep of 8, which is coarser than death_mode_over_time.py's estimate.
Read the ordering and the p-values, not the third decimal.

Run:
    python 4.predicting_cell_death_mode/scripts/specification_sweep.py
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
        "specification_sweep is a script, not a module: it runs its analysis and writes "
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
from scipy import stats
from utils.models import build_model
from test_plate_position import shuffle_labels_by_block
from utils.config import load_config, narrowed_timepoints
from utils.data_loading import (TREATMENT_COLUMNS, aggregate_fovs, drop_degenerate_features,
    feature_columns, feature_sets, list_columns, load_profiles)
from utils.labels import add_treatment_columns
from utils.results import resolve_output, write_results

config = load_config()
cols = list_columns(config, "normalized"); feats = feature_columns(cols)
meta = [c for c in TREATMENT_COLUMNS if c in cols]
f = add_treatment_columns(load_profiles(config, profile="normalized", columns=feats+meta, apply_window=True))
f, feats = drop_degenerate_features(f, feats)
wl = add_treatment_columns(aggregate_fovs(f, feats))
sets = feature_sets(config, feats)

import argparse
_ap = argparse.ArgumentParser(description=__doc__)
_ap.add_argument("--max-timepoint", type=int, default=99,
                 help="Narrow to this timepoint; the configured window "
                      "still applies and bounds it.")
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
_ap.add_argument("--block-shuffles", type=int, default=15,
                 help="Block shuffles averaged for the grouping "
                      "floor. At 3 the floor moved the gain "
                      "figures by up to 0.1 between time steps.")
from utils.notebooks import notebook_argv  # noqa: E402

_args = _ap.parse_args(notebook_argv())

def score(fr, fl):
    X=fr[fl].to_numpy(float); y=fr["Metadata_death_mode"].to_numpy(); g=fr["Metadata_Well"].to_numpy()
    if len(np.unique(y))<2: return np.nan
    p=np.empty_like(y)
    for a,b in LeaveOneGroupOut().split(X,y,g):
        m=build_model(0); m.fit(X[a],y[a]); p[b]=m.predict(X[b])
    return float(balanced_accuracy_score(y,p))

CLASS_SETS = {
 "all three":            ["pyroptosis","apoptosis","control"],
 "pyro vs apop":         ["pyroptosis","apoptosis"],
 "pyro vs control":      ["pyroptosis","control"],
 "apop vs control":      ["apoptosis","control"],
}
print(f"{'class set':<20}{'feature set':<16}{'acc':>7}{'floor':>8}{'gain':>8}   HCI-SYTOX")
out={}
rows=[]
for name, classes in CLASS_SETS.items():
    lab = wl.loc[wl["Metadata_death_mode"].isin(classes)]
    times = narrowed_timepoints(config.window, lab.Metadata_Time.unique(),
                                _args.max_timepoint, _args.time_step)
    gains={}
    for fs in ["hci","single_marker"]:
        fl=sets[fs]; g=[]
        for t in times:
            at=lab.loc[lab.Metadata_Time==t]
            sh=[shuffle_labels_by_block(at,100+r) for r in range(_args.block_shuffles)]
            g.append(score(at,fl)-float(np.nanmean([score(s,fl) for s in sh])))
        acc=np.mean([score(lab.loc[lab.Metadata_Time==t],fl) for t in times])
        gains[fs]=np.array(g)
        print(f"{name:<20}{fs:<16}{acc:>7.3f}{acc-np.mean(g):>8.3f}{np.mean(g):>+8.3f}", end="")
        rows.append({"class_set": name, "feature_set": fs,
                     "accuracy": float(acc),
                     "grouping_floor": float(acc - np.mean(g)),
                     "gain_above_floor": float(np.mean(g))})
        if fs=="single_marker":
            d=gains["hci"]-gains["single_marker"]
            p=stats.wilcoxon(d,alternative="greater").pvalue
            print(f"   {d.mean():+.3f} ahead {(d>0).mean():.0%} p={p:.3f}")
            out[name]=(d.mean(),p)
            rows[-1]["hci_minus_sytox"]=float(d.mean())
            rows[-1]["hci_ahead_fraction"]=float((d>0).mean())
            rows[-1]["p_value"]=float(p)
        else: print()

# Stamped so check_results.py can audit these numbers against the window.
_out = resolve_output(_args.output, Path(__file__).resolve().parents[1] / "results" / "specification_sweep.parquet")
_out.parent.mkdir(parents=True, exist_ok=True)
write_results(
    pd.DataFrame(rows),
    _out,
    config.window,
    settings={
        "max_timepoint": _args.max_timepoint,
        "time_step": _args.time_step,
        "n_timepoints": len(times),
        "block_shuffles": _args.block_shuffles,
        "profile": "normalized",
    },
)
