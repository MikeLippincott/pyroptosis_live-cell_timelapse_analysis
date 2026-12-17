"""When does each feature set first identify the death mode?

Why this script exists. Scoring the whole timelapse at once gives a per-well
accuracy of 1.000 for EVERY feature set, SYTOX and shape included. With 16
wells and 3 classes the measure saturates, so it cannot rank the feature
sets. Scoring one timepoint at a time removes the ceiling: early timepoints
are genuinely hard, so the feature set that succeeds there is the one that
reads the death mode first.

At each timepoint there are 16 labelled wells, one row each. The model is
fitted leave-one-well-out on those 16 rows, which makes the timepoint an
honest, independent test: no row of the held-out well is in training, and
no other timepoint leaks in either.

Run:
    python 4.predicting_cell_death_mode/scripts/death_mode_over_time.py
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
import pathlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import LeaveOneGroupOut


from test_plate_position import shuffle_labels_by_block  # noqa: E402
from utils.models import build_model
from train_death_mode import FEATURE_SETS  # noqa: E402

from utils.config import AnalysisWindow, load_config, repo_root  # noqa: E402
from utils.results import describe_path, write_results  # noqa: E402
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
from utils.splits import WellSplit, add_split_column  # noqa: E402

def score_one_timepoint(
    at_time: pd.DataFrame,
    features: list[str],
    seed: int,
    shuffle_labels: bool = False,
) -> float:
    """Return the leave-one-well-out balanced accuracy at one timepoint.

    Args:
        at_time: One row per well, at a single timepoint.
        features: Feature columns.
        seed: Random seed.
        shuffle_labels: Permute the labels, to build a null.

    Returns:
        Balanced accuracy, or nan when a class has too few wells to score.
    """
    labels = at_time["Metadata_death_mode"].to_numpy()
    if shuffle_labels:
        labels = np.random.default_rng(seed).permutation(labels)

    # Every class needs at least 2 wells: one to train on, one to hold out.
    _, counts = np.unique(labels, return_counts=True)
    if counts.min() < 2:
        return float("nan")

    X = at_time[features].to_numpy(dtype=float)
    groups = at_time["Metadata_Well"].to_numpy()

    predictions = np.empty_like(labels)
    for train_index, test_index in LeaveOneGroupOut().split(X, labels, groups):
        # A fold that loses a whole class cannot be scored fairly, but
        # dropping it would bias the result, so train on what remains.
        model = build_model(seed)
        model.fit(X[train_index], labels[train_index])
        predictions[test_index] = model.predict(X[test_index])

    return float(balanced_accuracy_score(labels, predictions))

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        default="normalized",
        choices=["normalized", "feature_selected"],
        help="Which profile file to read.",
    )
    parser.add_argument(
        "--time-step",
        type=int,
        default=8,
        help="Score every Nth timepoint.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument(
        "--output",
        default=None,
        help="Where to write the results. Use it to keep a run under one "
        "analysis window from overwriting another.",
    )
    parser.add_argument(
        "--max-timepoint",
        type=int,
        default=None,
        help="Score only timepoints up to this one. Use it to study the "
        "early window on its own.",
    )
    parser.add_argument(
        "--block-shuffles",
        type=int,
        default=15,
        help=(
            "Also score labels moved between treatments with the replicate "
            "blocks kept intact. This is the floor reachable from replicate "
            "grouping alone, and it differs between feature sets, so the "
            "raw accuracies cannot be compared without it."
        ),
    )
    parser.add_argument(
        "--null-repeats",
        type=int,
        default=5,
        help="Shuffled-label runs per timepoint, to build a null curve.",
    )
    return parser.parse_args(argv)

def main(argv: list[str] | None = None) -> int:
    """Score every feature set at every timepoint and write the curves."""
    args = parse_args(argv)
    config = load_config()

    split = WellSplit.from_json(repo_root() / "config" / "well_split.json")

    print(f"Profile:   {args.profile}")
    print(f"Window:    {config.window.label()}")
    print(f"Time step: every {args.time_step} timepoint(s)")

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

    well_level = aggregate_fovs(frame, features)
    well_level = add_treatment_columns(well_level)
    well_level = add_split_column(well_level, split)
    labelled = well_level.loc[well_level["Metadata_death_mode"].notna()]

    if args.max_timepoint is not None:
        labelled = labelled.loc[labelled["Metadata_Time"] <= args.max_timepoint]
    timepoints = sorted(labelled["Metadata_Time"].unique())[:: args.time_step]
    sets = feature_sets(config, features)
    print(
        f"\nScoring {len(timepoints)} timepoint(s), "
        f"{labelled['Metadata_Well'].nunique()} wells each"
    )

    records: list[dict] = []
    for name in FEATURE_SETS:
        feature_list = sets[name]
        if not feature_list:
            continue
        print(f"  {name} ({len(feature_list)} features) ...")
        for timepoint in timepoints:
            at_time = labelled.loc[labelled["Metadata_Time"] == timepoint]
            accuracy = score_one_timepoint(at_time, feature_list, args.seed)
            null_scores = [
                score_one_timepoint(
                    at_time, feature_list, args.seed + repeat, shuffle_labels=True
                )
                for repeat in range(args.null_repeats)
            ]
            block_scores = [
                score_one_timepoint(
                    shuffle_labels_by_block(at_time, args.seed + repeat),
                    feature_list,
                    args.seed,
                )
                for repeat in range(args.block_shuffles)
            ]
            records.append(
                {
                    "feature_set": name,
                    "Metadata_Time": int(timepoint),
                    "balanced_accuracy": accuracy,
                    "null_accuracy": float(np.nanmean(null_scores)),
                    "block_accuracy": (
                        float(np.nanmean(block_scores))
                        if block_scores
                        else float("nan")
                    ),
                }
            )

    results = pd.DataFrame(records)
    results_dir = repo_root() / "4.predicting_cell_death_mode" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = (
        pathlib.Path(args.output).resolve()
        if args.output
        else results_dir / "death_mode_over_time.parquet"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # --max-timepoint narrows the window for this run only, so stamp what
    # was actually scored rather than what the config asked for.
    effective = AnalysisWindow(
        start_timepoint=config.window.start_timepoint,
        end_timepoint=min(
            config.window.end_timepoint,
            args.max_timepoint or config.window.end_timepoint,
        ),
        source=(
            config.window.source
            if args.max_timepoint is None
            else f"{config.window.source}, narrowed by --max-timepoint"
        ),
        reason=config.window.reason,
    )
    write_results(
        results,
        out_path,
        effective,
        settings={
            "time_step": args.time_step,
            "null_repeats": args.null_repeats,
            "block_shuffles": args.block_shuffles,
            "profile": args.profile,
            "seed": args.seed,
        },
    )

    report_when_each_set_reaches(results, 0.8)
    print("\nMean balanced accuracy over time, by feature set")
    print(
        f"  {'feature set':<24}{'overall':>9}{'early':>9}{'late':>9}"
        f"{'null':>9}{'grouping':>10}{'gain':>8}"
    )
    early = results.loc[results["Metadata_Time"] < 100]
    late = results.loc[results["Metadata_Time"] >= 100]
    for name, group in results.groupby("feature_set"):
        print(
            f"  {name:<24}{group['balanced_accuracy'].mean():>9.3f}"
            f"{early.loc[early['feature_set'] == name, 'balanced_accuracy'].mean():>9.3f}"
            f"{late.loc[late['feature_set'] == name, 'balanced_accuracy'].mean():>9.3f}"
            f"{group['null_accuracy'].mean():>9.3f}"
            f"{group['block_accuracy'].mean():>10.3f}"
            f"{group['balanced_accuracy'].mean() - group['block_accuracy'].mean():>8.3f}"
        )

    # A path given on the command line may sit outside the repository, so
    # relative_to would raise rather than print.
    try:
        shown = describe_path(out_path)
    except ValueError:
        shown = out_path
    print(f"\nWrote {shown}")
    return 0

def report_when_each_set_reaches(results: pd.DataFrame, level: float) -> None:
    """When does each feature set first reach `level`, and does it stay there?

    Both READMEs carried a column headed "First holds 0.8" whose numbers no
    script produced: I computed them by hand and typed them in. They were
    also mislabelled. They are the first timepoint each set REACHES 0.8,
    which is not the same as holding it: HCI reaches 0.8 at timepoint 49 and
    then dips to 0.78 once, at timepoint 201, so the first timepoint from
    which it never falls below again is 209.

    Reporting both makes the difference visible instead of hiding it behind
    a verb.

    Args:
        results: Per-timepoint accuracies, one row per feature set and time.
        level: The accuracy to look for.
    """
    print(f"\nWhen each feature set reaches a balanced accuracy of {level}")
    print(f"  {'feature set':<24}{'first reaches':>14}{'never below after':>19}")
    for name in sorted(results["feature_set"].unique()):
        rows = results.loc[results["feature_set"] == name].sort_values(
            "Metadata_Time"
        )
        accuracy = rows["balanced_accuracy"].to_numpy()
        times = rows["Metadata_Time"].to_numpy()

        reached = times[accuracy >= level]
        first = int(reached[0]) if len(reached) else None

        sustained = None
        for index in range(len(accuracy)):
            if (accuracy[index:] >= level).all():
                sustained = int(times[index])
                break
        print(f"  {name:<24}{str(first):>14}{str(sustained):>19}")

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
