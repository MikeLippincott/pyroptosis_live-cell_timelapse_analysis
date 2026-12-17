"""Is a thin grouping-floor estimate BIASED, or merely noisy?

The audit tells the reader that too few block shuffles "UNDERESTIMATES"
the floor and so inflates every gain. That wording came from one
comparison: 3 shuffles gave 0.478 against 15 shuffles' 0.524.

But regenerating the two-class table moved the floor the OTHER way, from
0.828 at 5 shuffles to 0.776 at 15. One observation in each direction is
not a bias, so this measures it: estimate the floor many times at each
shuffle count and look at both the mean and the spread.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "4.predicting_cell_death_mode" / "scripts"))

# Deliberately NOT importing two_class_death_mode. That module runs its
# whole analysis at import time, including writing its results file, so
# importing it here overwrote two_class_death_mode.parquet with whatever
# arguments leaked through. The audit caught it; the fix is not to import
# a script that does work on import.
from sklearn.metrics import balanced_accuracy_score  # noqa: E402
from sklearn.model_selection import LeaveOneGroupOut  # noqa: E402

from test_plate_position import shuffle_labels_by_block  # noqa: E402
from train_death_mode import build_model  # noqa: E402
from utils.config import load_config, narrowed_timepoints  # noqa: E402
from utils.data_loading import (  # noqa: E402
    TREATMENT_COLUMNS,
    aggregate_fovs,
    drop_degenerate_features,
    feature_columns,
    feature_sets,
    list_columns,
    load_profiles,
)
from utils.labels import add_treatment_columns  # noqa: E402


def score(frame, features):
    """Leave-one-well-out balanced accuracy, as module 4 measures it."""
    splitter = LeaveOneGroupOut()
    truth, predicted = [], []
    groups = frame["Metadata_Well"]
    for train, test in splitter.split(frame[features], frame["Metadata_death_mode"], groups):
        model = build_model()
        model.fit(frame[features].iloc[train], frame["Metadata_death_mode"].iloc[train])
        predicted.extend(model.predict(frame[features].iloc[test]))
        truth.extend(frame["Metadata_death_mode"].iloc[test])
    return float(balanced_accuracy_score(truth, predicted))

_ap = argparse.ArgumentParser(description=__doc__)
_ap.add_argument("--max-timepoint", type=int, default=99,
                 help="Narrow to this timepoint; the configured window "
                      "still applies and bounds it.")
_ap.add_argument("--time-step", type=int, default=12)
_ap.add_argument("--repeats", type=int, default=12,
                 help="How many independent floor estimates per shuffle "
                      "count. The spread across these is the measurement.")
_args = _ap.parse_args()
_config = load_config()

_columns = list_columns(_config, "normalized")
_features = feature_columns(_columns)
_meta = [c for c in TREATMENT_COLUMNS if c in _columns]
_frame = add_treatment_columns(
    load_profiles(_config, profile="normalized",
                  columns=_features + _meta, apply_window=True)
)
_frame, _features = drop_degenerate_features(_frame, _features)
_well_level = add_treatment_columns(aggregate_fovs(_frame, _features))
sets = feature_sets(_config, _features)
lab = _well_level.loc[
    _well_level["Metadata_death_mode"].isin(["pyroptosis", "apoptosis"])
]

times = narrowed_timepoints(_config.window, lab.Metadata_Time.unique(),
                            _args.max_timepoint, _args.time_step)
print(f"{len(times)} timepoints, HCI features, early window\n")

rows = []
for n_shuffles in (3, 5, 10, 15, 30):
    for repeat in range(_args.repeats):
        base = 1000 * repeat + 7
        floors = []
        for t in times:
            at = lab.loc[lab.Metadata_Time == t]
            shuffled = [
                shuffle_labels_by_block(at, base + r) for r in range(n_shuffles)
            ]
            floors.append(
                float(np.mean([score(s, sets["hci"]) for s in shuffled]))
            )
        rows.append({"n_shuffles": n_shuffles, "floor": float(np.mean(floors))})

frame = pd.DataFrame(rows)
print(f"  {'shuffles':>9}{'mean floor':>12}{'sd':>9}{'min':>8}{'max':>8}")
for n, group in frame.groupby("n_shuffles"):
    print(
        f"  {n:>9}{group.floor.mean():>12.3f}{group.floor.std():>9.3f}"
        f"{group.floor.min():>8.3f}{group.floor.max():>8.3f}"
    )

reference = frame.loc[frame.n_shuffles == 30, "floor"].mean()
print(f"\n  Taking 30 shuffles as the reference ({reference:.3f}):")
for n, group in frame.groupby("n_shuffles"):
    bias = group.floor.mean() - reference
    print(f"    {n:>3} shuffles: bias {bias:+.3f}, spread {group.floor.std():.3f}")
print(
    "\n  A bias small against the spread means a thin estimate is NOISY,\n"
    "  not systematically low, and the audit's wording is wrong."
)
