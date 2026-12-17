"""Do the held-out compound calls survive changing the model's class set?

held_out_stability refits once per training well left out and reports how
often the top class stays top. UM5856 reads pyroptosis in 100% of those
refits, which I reported as the call being robust.

It is not. That measure varies ONE thing, which well trains the model, and
a call can be perfectly stable to dropping wells while depending entirely
on something it never varies: which classes the model may choose from.

This script refits with the control class removed, so the model must choose
between pyroptosis and apoptosis. The three-class call on UM5856 at 10 uM
reverses, from pyroptosis in 100% of refits to apoptosis in 100% of them.

Which model is right is a separate question, and the three-class one is
probably the better fit for held-out compounds, since control is a real
possibility for several of them and this script's forced binary choice
assigns pyroptosis to compounds that are plainly quiet. The point is
narrower and survives that: a call that reverses under a defensible
alternative specification cannot be described as robust on the strength of
leave-one-well-out agreement alone.

Run:
    python 4.predicting_cell_death_mode/scripts/held_out_specification_check.py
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
        "held_out_specification_check is a script, not a module: it runs its analysis and writes "
        "its results file at import time. Import what you need from utils, "
        "or run this script as a subprocess."
    )

import sys
from pathlib import Path
import pandas as pd
ROOT = Path("/home/lippincm/4TB_A/pyroptosis_live-cell_timelapse_analysis")
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/"4.predicting_cell_death_mode"/"scripts"))
from train_death_mode import held_out_stability
from utils.config import load_config, narrowed_timepoints
from utils.data_loading import (TREATMENT_COLUMNS, aggregate_fovs, drop_degenerate_features,
    feature_columns, feature_sets, list_columns, load_profiles)
from utils.labels import add_treatment_columns
from utils.results import describe_path, resolve_output, write_results

config = load_config()
cols = list_columns(config, "normalized"); feats = feature_columns(cols)
meta = [c for c in TREATMENT_COLUMNS if c in cols]
f = add_treatment_columns(load_profiles(config, profile="normalized", columns=feats+meta, apply_window=True))
f, feats = drop_degenerate_features(f, feats)
wl = add_treatment_columns(aggregate_fovs(f, feats))
import argparse, pandas as pd
_ap = argparse.ArgumentParser(description=__doc__)
_ap.add_argument("--max-timepoint", type=int, default=None,
                 help="Narrow to this timepoint; the configured window still "
                      "applies and bounds it. Default is the window.")
_ap.add_argument(
    "--output",
    default=None,
    help=(
        "Where to write the results. Use it to keep an "
        "exploratory run from overwriting the published file, "
        "which has happened twice. Default is the canonical path."
    ),
)
_ap.add_argument("--time-step", type=int, default=8,
                 help="Every Nth timepoint. This was a hardcoded 24, which is "
                      "above the audit's smoke threshold, so the script's own "
                      "default produced a run too coarse to report.")
from utils.notebooks import notebook_argv  # noqa: E402

_args = _ap.parse_args(notebook_argv())
times = narrowed_timepoints(config.window, wl.Metadata_Time.unique(),
                            _args.max_timepoint, _args.time_step)
wl = wl.loc[wl.Metadata_Time.isin(times)]
sets = feature_sets(config, feats)

lab2 = wl.loc[wl["Metadata_death_mode"].isin(["pyroptosis","apoptosis"])]
held  = wl.loc[wl["Metadata_death_mode"].isna()]
print(f"trained on {lab2.Metadata_Well.nunique()} wells (pyroptosis + apoptosis only)")
print("Forced 2-way call: no control class to retreat to.\n")
_rows = []
for name in ["hci","single_marker"]:
    st = held_out_stability(lab2, held, sets[name], "Metadata_death_mode", 0)
    for _t, _r in st.iterrows():
        _rows.append({"feature_set": name, "compound": str(_t),
                      "call": _r["call"], "agreement": float(_r["agreement"]),
                      "p_min": float(_r["p_min"]), "p_max": float(_r["p_max"]),
                      "classes": "pyroptosis_vs_apoptosis"})
    print(f"=== {name} ===")
    print(f"  {'compound':<24}{'call':<12}{'agree':>7}{'p range':>14}")
    for t,r in st.iterrows():
        flag = "" if r['agreement']>=0.9 else "  UNSTABLE"
        print(f"  {t:<24}{r['call']:<12}{r['agreement']:>6.0%}  {r['p_min']:.2f}-{r['p_max']:.2f}{flag}")
    print()

_out = write_results(
    pd.DataFrame(_rows),
    resolve_output(_args.output, ROOT / "4.predicting_cell_death_mode" / "results" / "held_out_specification.parquet"),
    config.window,
    {"max_timepoint": _args.max_timepoint, "time_step": _args.time_step,
     "n_timepoints": len(times), "classes": "pyroptosis_vs_apoptosis",
     "profile": "normalized"},
)
print(f"Wrote {describe_path(_out)}")
