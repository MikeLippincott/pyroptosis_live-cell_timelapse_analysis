"""Which CL640 feature family carries the signal, and is it the channel?

channel_contribution.py isolated CL640. This splits it by feature family,
on pyroptosis versus control inside module 1's clean window, timepoints
1 to 69:

    family               n      acc    floor    gain     p
    Intensity           39    0.741   0.478   +0.262   0.001
    Texture            156    0.674   0.614   +0.060   0.143
    Granularity         48    0.338   0.538   -0.200   0.999
    RadialDistribution 212    0.611   0.549   +0.063   0.056
    CL640, all         455    0.671   0.552   +0.119   0.007

Intensity carries it, with 39 features, and beats all 455 CL640 features
together and all 1348 HCI features (+0.215). Adding the other 416 features
dilutes it. So the signal is in how much CL640 signal a cell carries, not
in how that signal is spatially arranged.

That a 39-feature set wins invites an objection: maybe the result is about
dimensionality rather than channel, since fewer features cannot memorize
which well is which and so face a lower floor. CL640 Intensity's floor is
0.478, near chance, against 0.552 for all of CL640.

Comparing the same family across all four channels answers it. Same window,
same floor method, matched feature counts:

    CL488 Intensity       45   -0.201   p = 1.000
    CL640 Intensity       39   +0.262   p = 0.001
    NucleoLive Intensity  41   +0.083   p = 0.132
    SYTOX Intensity       45   -0.272   p = 1.000
    all four Intensity   170   +0.003   p = 0.433

With 45 features against CL640's 39, SYTOX Intensity sits at -0.272 and is
above its floor at none of the 18 timepoints. The advantage is the channel,
not the feature count.

Pooling all four intensity families destroys the signal, +0.003, because
CL488 and SYTOX contribute noise the model cannot ignore.

On multiplicity. CL640 was chosen after seeing it win among 4 channels, and
Intensity among 4 families, so 16 comparisons. Bonferroni leaves p = 0.016,
still significant, and the matched-family comparison above was specified
before it was run.

Caveats. Ten wells, and the floor averages 3 block shuffles.

Run:
    python 4.predicting_cell_death_mode/scripts/feature_family_contribution.py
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
        "feature_family_contribution is a script, not a module: it runs its analysis and writes "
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
    feature_columns, list_columns, load_profiles)
from utils.labels import add_treatment_columns
from utils.results import resolve_output, write_results

config = load_config()
cols = list_columns(config, "normalized"); feats = feature_columns(cols)
meta = [c for c in TREATMENT_COLUMNS if c in cols]
f = add_treatment_columns(load_profiles(config, profile="normalized", columns=feats+meta, apply_window=True))
f, feats = drop_degenerate_features(f, feats)
wl = add_treatment_columns(aggregate_fovs(f, feats))

CL = [c for c in feats if "CL640" in c]
FAMILIES = {n: [c for c in CL if c.split("_")[1] == n]
            for n in ["Intensity","Texture","Granularity","RadialDistribution"]}
FAMILIES["CL640, all"] = CL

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
print(f"narrowed to <={_args.max_timepoint}, {len(times)} timepoints\n")
print(f"  {'family':<22}{'n':>5}{'acc':>8}{'floor':>8}{'gain':>8}{'>0 at':>7}{'p':>8}")
rows = []
for name, fl in FAMILIES.items():
    g=[];accs=[]
    for t in times:
        at=lab.loc[lab.Metadata_Time==t]
        sh=[shuffle_labels_by_block(at,100+r) for r in range(_args.block_shuffles)]
        a=score(at,fl); accs.append(a); g.append(a-float(np.mean([score(s,fl) for s in sh])))
    g=np.array(g); p=stats.wilcoxon(g,alternative="greater").pvalue
    print(f"  {name:<22}{len(fl):>5}{np.mean(accs):>8.3f}{np.mean(accs)-g.mean():>8.3f}{g.mean():>+8.3f}{(g>0).mean():>6.0%}{p:>8.3f}")
    rows.append({
        "family": name,
        "n_features": len(fl),
        "accuracy": float(np.mean(accs)),
        "grouping_floor": float(np.mean(accs) - g.mean()),
        "gain_above_floor": float(g.mean()),
        "fraction_above_floor": float((g > 0).mean()),
        "p_value": float(p),
    })

# Stamped so check_results.py can audit these numbers against the window.
_out = resolve_output(_args.output, Path(__file__).resolve().parents[1] / "results" / "feature_family_contribution.parquet")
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
