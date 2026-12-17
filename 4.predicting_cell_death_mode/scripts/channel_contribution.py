"""Which HCI channel carries the early pyroptosis signal?

specification_sweep.py narrowed the result to pyroptosis specifically. This
asks which of the three HCI channels carries it, scoring each channel's
features alone against its own grouping floor on pyroptosis versus control.

Run over timepoints below 100 the answer looks ambiguous, because shape
alone reaches +0.181 (p = 0.034), close to the +0.221 the three channels
reach together. Shape features are channel-independent morphology, and
module 1 found control wells gain 74.6% in cell count, so shape could be
reading crowding rather than death.

Module 1's proposed clean window separates the two. Inside timepoints 1 to
69, before the drifts module 1 measured take hold:

    channel        n feat    gain    >0 at    p
    CL488            460    +0.019    67%    0.261
    CL640            455    +0.119    78%    0.007
    NucleoLive       433    +0.063    67%    0.066
    SYTOX            460    -0.183    28%    0.999
    shape            300    +0.071    61%    0.123
    HCI, all three  1348    +0.215    78%    0.001

Shape collapses from +0.181 to +0.071 and loses significance, which is what
the crowding explanation predicts and what the earlier whole-feature-set
run also found. CL640 strengthens, from +0.085 to +0.119, and is the only
single channel significant inside the clean window. SYTOX falls further
below its floor.

So under the cleanest conditions available the early pyroptosis signal is
carried by CL640, with NucleoLive marginal and CL488 absent. The three
channels together still beat any one of them (+0.215 against +0.119), so
the information is complementary rather than concentrated.

What CL640 reports biologically is not something this analysis can say, and
it is the obvious thing to check against the dye's documented behaviour.

Caveats. Ten wells, and the floor averages 3 block shuffles, so read the
ordering and the p-values rather than the third decimal. The clean window
is also not yet applied repository-wide; this script narrows to it itself.

Run:
    python 4.predicting_cell_death_mode/scripts/channel_contribution.py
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
        "channel_contribution is a script, not a module: it runs its analysis and writes "
        "its results file at import time. Import what you need from utils, "
        "or run this script as a subprocess."
    )

import sys
from pathlib import Path
import numpy as np, pandas as pd, pandas as pd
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
CHANNELS = {n:[c for c in feats if n.lower() in c.lower()]
            for n in ["CL488","CL640","NucleoLive","SYTOX"]}
CHANNELS["shape"] = feature_sets(config, feats)["shape"]
CHANNELS["HCI (all three)"] = feature_sets(config, feats)["hci"]

def score(fr, fl):
    X=fr[fl].to_numpy(float); y=fr["Metadata_death_mode"].to_numpy(); g=fr["Metadata_Well"].to_numpy()
    p=np.empty_like(y)
    for a,b in LeaveOneGroupOut().split(X,y,g):
        m=build_model(0); m.fit(X[a],y[a]); p[b]=m.predict(X[b])
    return float(balanced_accuracy_score(y,p))

lab = wl.loc[wl["Metadata_death_mode"].isin(["pyroptosis","control"])]
import argparse
_ap = argparse.ArgumentParser(description=__doc__)
_ap.add_argument("--max-timepoint", type=int, default=69,
                 help="Narrow to this timepoint. The default of 69 is "
                      "module 1's proposed clean window; the configured "
                      "window still applies and bounds it.")
_ap.add_argument(
    "--output",
    default=None,
    help=(
        "Where to write the results. Use it to keep an "
        "exploratory run from overwriting the published file, "
        "which has happened twice. Default is the canonical path."
    ),
)
_ap.add_argument("--time-step", type=int, default=4)
_ap.add_argument("--block-shuffles", type=int, default=15,
                 help="Block shuffles averaged for the grouping "
                      "floor. At 3 the floor moved the gain "
                      "figures by up to 0.1 between time steps.")
from utils.notebooks import notebook_argv  # noqa: E402

_args = _ap.parse_args(notebook_argv())
times = narrowed_timepoints(config.window, lab.Metadata_Time.unique(),
                            _args.max_timepoint, _args.time_step)
print(f"pyroptosis vs control | window {config.window.label()}")
print(f"narrowed to <={_args.max_timepoint}, {len(times)} timepoints, {lab.Metadata_Well.nunique()} wells\n")
print(f"  {'channel':<18}{'n feat':>7}{'acc':>8}{'floor':>8}{'gain':>8}{'>0 at':>7}{'p':>8}")
rows = []
for name, fl in CHANNELS.items():
    g=[]; accs=[]
    for t in times:
        at=lab.loc[lab.Metadata_Time==t]
        sh=[shuffle_labels_by_block(at,100+r) for r in range(_args.block_shuffles)]
        a=score(at,fl); accs.append(a); g.append(a-float(np.mean([score(s,fl) for s in sh])))
    g=np.array(g)
    p=stats.wilcoxon(g,alternative="greater").pvalue
    print(f"  {name:<18}{len(fl):>7}{np.mean(accs):>8.3f}{np.mean(accs)-g.mean():>8.3f}{g.mean():>+8.3f}{(g>0).mean():>6.0%}{p:>8.3f}")
    rows.append({
        "channel": name,
        "n_features": len(fl),
        "accuracy": float(np.mean(accs)),
        "grouping_floor": float(np.mean(accs) - g.mean()),
        "gain_above_floor": float(g.mean()),
        "fraction_above_floor": float((g > 0).mean()),
        "p_value": float(p),
    })

# Stamped so check_results.py can audit these numbers against the window.
_out = resolve_output(_args.output, Path(__file__).resolve().parents[1] / "results" / "channel_contribution.parquet")
_out.parent.mkdir(parents=True, exist_ok=True)
write_results(
    pd.DataFrame(rows),
    _out,
    config.window,
    settings={
        "max_timepoint": _args.max_timepoint,
        "time_step": _args.time_step,
        "block_shuffles": _args.block_shuffles,
        "n_timepoints": len(times),
        "classes": "pyroptosis vs control",
        "profile": "normalized",
    },
)
