"""Per-class recall over time, which exposes what the early accuracy is.

Why this exists. The headline result is a balanced accuracy per timepoint,
which averages three classes into one number. Splitting it shows something
the average hides, and the finding is uncomfortable rather than convenient.

At timepoint 1, before any drug could have acted, HCI already classifies
the dying treatments at 83 to 100 percent recall. Nothing has happened
biologically, so that is not detection. It is the model recognizing WHICH
WELLS ARE WHICH, which on this plate is the same as recognizing where they
sit, because each treatment's replicates are adjacent.

The class that fails early is the control. DMSO is the only condition whose
wells are scattered across the plate (B2, F4, M3, M4) rather than blocked,
so it is the one class plate position cannot identify. Control recall runs
0.25, 0.00, 0.50 at the first scored timepoints while the blocked classes
sit near 1.00.

That is the plate confound, visible directly rather than inferred. It is
also why the headline number is the GAIN above each feature set's own
grouping floor and not the raw accuracy: the raw accuracy at timepoint 1 is
almost entirely well identity, and the gain above floor is correctly near
zero there.

Run:
    python 4.predicting_cell_death_mode/scripts/per_class_recall.py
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
from sklearn.model_selection import LeaveOneGroupOut


from utils.models import build_model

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
from utils.results import resolve_output, write_results  # noqa: E402

# The control wells are scattered; every other condition is blocked.
SCATTERED_LABEL = "control"

def recall_per_class(
    at_time: pd.DataFrame, features: list[str], seed: int
) -> dict[str, float]:
    """Leave-one-well-out recall for each class at one timepoint.

    Args:
        at_time: Labelled rows at a single timepoint.
        features: Feature columns.
        seed: Random seed.

    Returns:
        Recall per class label.
    """
    X = at_time[features].to_numpy(dtype=float)
    y = at_time["Metadata_death_mode"].to_numpy()
    groups = at_time["Metadata_Well"].to_numpy()

    predicted = np.empty_like(y)
    for train_index, test_index in LeaveOneGroupOut().split(X, y, groups):
        model = build_model(seed)
        model.fit(X[train_index], y[train_index])
        predicted[test_index] = model.predict(X[test_index])

    return {
        str(label): float((predicted[y == label] == label).mean())
        for label in np.unique(y)
    }

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default=None,
        help=(
            "Where to write the results. Use it to keep an exploratory "
            "run from overwriting the published file. Default is the "
            "canonical path."
        ),
    )
    parser.add_argument(
        "--profile", default="normalized", choices=["normalized", "feature_selected"]
    )
    parser.add_argument("--feature-set", default="hci")
    parser.add_argument("--time-step", type=int, default=12)
    parser.add_argument(
        "--early-until",
        type=int,
        default=40,
        help="Timepoints up to this count as early, before a drug has "
        "plausibly produced a visible phenotype.",
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)

def main(argv: list[str] | None = None) -> int:
    """Report recall per class over time."""
    args = parse_args(argv)
    config = load_config()

    print(f"Profile:     {args.profile}")
    print(f"Feature set: {args.feature_set}")
    print(f"Window:      {config.window.label()}")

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

    well_level = add_treatment_columns(aggregate_fovs(frame, features))
    labelled = well_level.loc[well_level["Metadata_death_mode"].notna()]
    chosen = feature_sets(config, features)[args.feature_set]

    timepoints = sorted(labelled["Metadata_Time"].unique())[:: args.time_step]
    records = []
    for timepoint in timepoints:
        at_time = labelled.loc[labelled["Metadata_Time"] == timepoint]
        for label, value in recall_per_class(at_time, chosen, args.seed).items():
            records.append(
                {"Metadata_Time": int(timepoint), "label": label, "recall": value}
            )

    results = pd.DataFrame(records)
    write_results(
        results,
        resolve_output(args.output, Path(__file__).resolve().parents[1] / "results" / "per_class_recall.parquet"),
        config.window,
        settings={
            "time_step": args.time_step,
            "n_timepoints": len(timepoints),
            "early_until": args.early_until,
            "feature_set": args.feature_set,
            "profile": args.profile,
        },
    )
    table = results.pivot_table(index="label", columns="Metadata_Time", values="recall")
    print("\nRecall per class, leave one well out")
    print(table.round(2).to_string())

    early = results.loc[results["Metadata_Time"] <= args.early_until]
    by_label = early.groupby("label")["recall"].mean().sort_values()
    print(f"\nMean recall up to timepoint {args.early_until}")
    for label, value in by_label.items():
        note = "  <- the only class whose wells are scattered" if (
            label == SCATTERED_LABEL
        ) else ""
        print(f"  {label:<14}{value:.3f}{note}")

    if SCATTERED_LABEL in by_label.index:
        others = by_label.drop(SCATTERED_LABEL).mean()
        gap = others - by_label[SCATTERED_LABEL]
        print(
            f"\n  The blocked classes average {others:.3f} early against "
            f"{by_label[SCATTERED_LABEL]:.3f} for the scattered one, a gap "
            f"of {gap:.3f}."
        )
        if gap > 0.2:
            print(
                "  Before a drug has acted there is no biological signal to "
                "find, so recall this high on the blocked classes is the "
                "model recognizing which wells are which. The scattered "
                "class is the one plate position cannot identify, and it is "
                "the one that fails."
            )
            print(
                "  This is why the headline number is the gain above each "
                "feature set's own grouping floor rather than the raw "
                "accuracy. Read death_mode_over_time.png's lower panel."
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
