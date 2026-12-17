"""Do HCI features encode plate position more strongly than SYTOX?

Why this matters. Module 2 reports that HCI reaches a higher mAP than SYTOX
early, and mAP rewards a well for resembling its own replicates. On this
plate a treatment's replicates are adjacent, so "resembles its replicates"
and "resembles its neighbours" are the same statement. Module 4 already
found that the two feature sets do NOT share a grouping floor: HCI reaches
0.651 from replicate structure alone against SYTOX's 0.571.

That raises a specific worry. If HCI features simply carry more spatial
information, then HCI's mAP advantage could be a position artifact rather
than biology, and module 2's result would mean much less than it appears to.

The test. Predict a well's plate ROW and COLUMN from its features, using
only the DMSO control wells so that no treatment effect can help. Any
accuracy above chance is position leaking into the features: illumination
gradients, edge effects, focus drift across the plate.

Read it as a comparison, not as an absolute. The question is whether HCI
leaks MORE position than SYTOX, because only a difference between them can
explain a difference in their mAP.

Run:
    python 2.EDA/scripts/test_position_encoding.py
"""

from __future__ import annotations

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

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler


from utils.config import load_config  # noqa: E402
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

CONTROL_TREATMENT = "DMSO"

# Below this, a negative R2 means the regression is unidentifiable rather
# than uninformative. A model that says nothing scores about 0; one that
# scores -1,000 has been fitted to noise on too few wells.
UNIDENTIFIABLE_R2 = -10.0

def add_position(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the plate row and column of each well as numbers."""
    out = frame.copy()
    wells = out["Metadata_Well"].astype(str)
    out["Metadata_row"] = wells.str[0].map(lambda c: ord(c) - ord("A"))
    out["Metadata_column"] = wells.str[1:].astype(int)
    return out

def position_r2(
    frame: pd.DataFrame, features: list[str], target: str, seed: int
) -> float:
    """How well do these features predict a well's position?

    Leave one well out, so a well is never predicted from itself.

    Args:
        frame: Control wells only, one row per well per timepoint.
        features: The feature columns.
        target: Metadata_row or Metadata_column.
        seed: Unused by Ridge, kept for a consistent signature.

    Returns:
        The coefficient of determination, which is 0 when the features say
        nothing beyond the mean and 1 when position is read off exactly.
        It can go negative, which also means "no information".
    """
    X = frame[features].to_numpy(dtype=float)
    y = frame[target].to_numpy(dtype=float)
    groups = frame["Metadata_Well"].to_numpy()

    predictions = np.empty_like(y)
    for train_index, test_index in LeaveOneGroupOut().split(X, y, groups):
        scaler = StandardScaler().fit(X[train_index])
        model = Ridge(alpha=100.0)
        model.fit(scaler.transform(X[train_index]), y[train_index])
        predictions[test_index] = model.predict(scaler.transform(X[test_index]))

    residual = float(np.sum((y - predictions) ** 2))
    total = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - residual / total if total > 0 else 0.0

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile", default="normalized", choices=["normalized", "feature_selected"]
    )
    parser.add_argument("--time-step", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)

def main(argv: list[str] | None = None) -> int:
    """Compare how much position each feature set carries."""
    args = parse_args(argv)
    config = load_config()

    print(f"Profile: {args.profile}")
    print(f"Window:  {config.window.label()}")

    all_columns = list_columns(config, args.profile)
    features = feature_columns(all_columns)
    metadata_wanted = [c for c in TREATMENT_COLUMNS if c in all_columns]

    frame = load_profiles(
        config,
        profile=args.profile,
        columns=features + metadata_wanted,
        apply_window=True,
    )
    frame = add_treatment_columns(frame)
    frame, features = drop_degenerate_features(frame, features)

    well_level = add_position(add_treatment_columns(aggregate_fovs(frame, features)))
    timepoints = sorted(well_level["Metadata_Time"].unique())[:: args.time_step]
    well_level = well_level.loc[well_level["Metadata_Time"].isin(timepoints)]

    controls = well_level.loc[
        well_level["Metadata_treatment"] == CONTROL_TREATMENT
    ]
    n_wells = controls["Metadata_Well"].nunique()
    if n_wells < 3:
        raise ValueError(
            f"Only {n_wells} control well(s); leave-one-well-out needs 3."
        )

    print(
        f"\n{n_wells} control wells, {len(timepoints)} timepoint(s). "
        "Treated wells are excluded so no treatment effect can help."
    )
    print("\nR2 predicting plate position from features, leave one well out")
    print(f"  {'feature set':<24}{'row':>9}{'column':>9}")

    sets = feature_sets(config, features)
    scores: dict[str, float] = {}
    for name in ("hci", "single_marker", "shape"):
        row = position_r2(controls, sets[name], "Metadata_row", args.seed)
        col = position_r2(controls, sets[name], "Metadata_column", args.seed)
        scores[name] = max(row, col)
        print(f"  {name:<24}{row:>9.3f}{col:>9.3f}")

    # An R2 far below zero is not "no information". It means the model is
    # unidentifiable: leave-one-well-out leaves 3 training wells against
    # 1,348 features, so the fit is arbitrary and its sign says nothing.
    # Reading that as an all-clear would be a false negative dressed up as
    # a result.
    worst = min(scores.values())
    if worst < UNIDENTIFIABLE_R2:
        print(
            f"\nINCONCLUSIVE. The worst R2 is {worst:,.0f}, which is not "
            "evidence that position is absent: it means the regression is "
            "unidentifiable."
        )
        print(
            f"  Leave-one-well-out leaves {n_wells - 1} training wells "
            "against up to "
            f"{max(len(sets[n]) for n in ('hci', 'single_marker', 'shape')):,}"
            " features, so the fit is arbitrary."
        )
        print(
            "  This plate cannot answer the question. It has 4 control "
            "wells, and every other well carries a treatment effect that "
            "would be read as position. A plate with more scattered "
            "controls could answer it."
        )
        print(
            "  So module 2's mAP advantage is NOT cleared of the position "
            "confound by this test. It is untested."
        )
        return 0

    print(
        "\nR2 at or below 0 means the features carry no position beyond the "
        "mean, which is the result that leaves module 2 standing."
    )
    gap = scores["hci"] - scores["single_marker"]
    if max(scores["hci"], scores["single_marker"]) <= 0.0:
        print(
            "  Neither feature set predicts position, so HCI's mAP "
            "advantage is not a position artifact."
        )
    elif gap > 0.2:
        print(
            f"  WARNING: HCI carries more position than SYTOX by {gap:.3f}. "
            "Module 2's advantage may be partly spatial."
        )
    else:
        print(
            f"  HCI minus SYTOX in position R2 is {gap:+.3f}, too small to "
            "explain the mAP advantage."
        )

    print(
        "\nCaveat: with only "
        f"{n_wells} control wells this test has little power, and the "
        "controls are scattered while treatments are blocked, so it does "
        "not reproduce the exact geometry the treated wells sit in."
    )
    return 0

# run_step reads the real command line as a script and takes the
# defaults in a notebook, and raises only when the step fails.
#
# The guard still matters in a notebook, where __name__ is
# __main__ and the cell runs. Without it, importing the
# converted script runs the whole analysis: pytest collects the
# steps named test_*.py, so an unguarded call made them execute
# at collection and parse pytest's own argv.
from utils.notebooks import run_step  # noqa: E402

if __name__ == "__main__":
    run_step(main)
