"""Plot death-mode accuracy per timepoint, one line per feature set.

Scored over the whole timelapse, every feature set reaches a per-well
accuracy of 1.000, so the measure cannot rank them. Per timepoint the
ceiling is gone: the feature set that is accurate at EARLY timepoints is the
one that reads the death mode first.

Run:
    python 4.predicting_cell_death_mode/scripts/plot_death_mode_over_time.py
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

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


from utils.config import load_config, repo_root  # noqa: E402
from utils.plotting import label_time_axis  # noqa: E402
from utils.results import (  # noqa: E402
    describe_path,
    figure_stamp,
    read_results,
    settings_of,
)

FEATURE_SET_LABELS = {
    "hci": "HCI",
    "single_marker": "SYTOX",
    "hci_and_single_marker": "HCI + SYTOX",
    "shape": "shape only",
}

FEATURE_SET_COLOURS = {
    "hci": "#4c72b0",
    "single_marker": "#c44e52",
    "hci_and_single_marker": "#55a868",
    "shape": "#937860",
}

def first_sustained_crossing(
    curve: pd.DataFrame, threshold: float, consecutive: int = 2
) -> int | None:
    """Return the first timepoint from which the curve stays above a level.

    The crossing must hold for several scored timepoints in a row, so one
    lucky timepoint cannot claim an early detection.

    Args:
        curve: Rows with Metadata_Time and balanced_accuracy, sorted by time.
        threshold: Accuracy to reach.
        consecutive: How many scored timepoints in a row must exceed it.

    Returns:
        The timepoint, or None when the curve never sustains it.
    """
    above = (curve["balanced_accuracy"] >= threshold).to_numpy()
    times = curve["Metadata_Time"].to_numpy()
    run = 0
    for index, is_above in enumerate(above):
        run = run + 1 if is_above else 0
        if run >= consecutive:
            return int(times[index - consecutive + 1])
    return None

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-floor",
        dest="show_floor",
        action="store_false",
        help="Hide each feature set's grouping floor. The floor is what the "
        "set reaches without the labels meaning anything, and it differs "
        "between sets, so hiding it overstates whichever set has the "
        "higher floor.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.8,
        help="Accuracy used to report when each feature set first detects.",
    )
    parser.add_argument(
        "--smooth",
        type=int,
        default=3,
        help="Rolling median width, to damp single-timepoint noise.",
    )
    return parser.parse_args(argv)

def main(argv: list[str] | None = None) -> int:
    """Draw the per-timepoint accuracy figure."""
    args = parse_args(argv)
    config = load_config()

    results_path = (
        repo_root() / "4.predicting_cell_death_mode" / "results" /
        "death_mode_over_time.parquet"
    )
    if not results_path.is_file():
        raise FileNotFoundError(
            f"{results_path} not found. Run death_mode_over_time.py first."
        )
    results = read_results(results_path, config.window)

    has_floor = "block_accuracy" in results.columns and (
        results["block_accuracy"].notna().any()
    )
    if args.show_floor and has_floor:
        fig, (axis, lower) = plt.subplots(
            2, 1, figsize=(8.5, 7.2), sharex=True,
            gridspec_kw={"height_ratios": [2, 1]},
        )
    else:
        fig, axis = plt.subplots(figsize=(8.5, 5))
        lower = None

    print(
        f"First timepoint holding balanced accuracy >= {args.threshold} "
        f"for {2} scored timepoints:"
    )
    for feature_set, group in results.groupby("feature_set"):
        curve = group.sort_values("Metadata_Time").copy()
        curve["balanced_accuracy"] = (
            curve["balanced_accuracy"]
            .rolling(args.smooth, center=True, min_periods=1)
            .median()
        )
        axis.plot(
            curve["Metadata_Time"],
            curve["balanced_accuracy"],
            color=FEATURE_SET_COLOURS.get(feature_set, "grey"),
            label=FEATURE_SET_LABELS.get(feature_set, feature_set),
            linewidth=1.8,
        )
        crossing = first_sustained_crossing(curve, args.threshold)
        print(
            f"  {FEATURE_SET_LABELS.get(feature_set, feature_set):<16}"
            f"{crossing if crossing is not None else 'never'}"
        )

    # The shuffled-label null, averaged over feature sets: the floor.
    null_curve = (
        results.groupby("Metadata_Time")["null_accuracy"].mean().reset_index()
    )
    axis.plot(
        null_curve["Metadata_Time"],
        null_curve["null_accuracy"],
        color="black",
        linestyle="--",
        linewidth=1.2,
        label="shuffled labels (null)",
    )
    axis.axhline(args.threshold, color="grey", linestyle=":", linewidth=0.8)

    # The lower panel is the controlled version of the upper one. Each
    # feature set has its OWN grouping floor, the accuracy reachable when
    # labels are moved between treatments but replicate blocks stay intact,
    # and those floors are not equal. Only the distance above a set's own
    # floor is information about the death mode.
    if lower is not None:
        for feature_set, group in results.groupby("feature_set"):
            curve = group.sort_values("Metadata_Time").copy()
            gain = (curve["balanced_accuracy"] - curve["block_accuracy"])
            lower.plot(
                curve["Metadata_Time"],
                gain.rolling(args.smooth, center=True, min_periods=1).median(),
                color=FEATURE_SET_COLOURS.get(feature_set, "grey"),
                linewidth=1.6,
            )
        lower.axhline(0.0, color="black", linewidth=1.0)
        lower.set_ylabel("gain above\nown grouping floor", fontsize=9)
        label_time_axis(lower, config, hours=False)
        # Headroom so the note never sits on top of a curve.
        bottom, top = lower.get_ylim()
        lower.set_ylim(bottom - 0.12, top)
        lower.text(
            0.01, 0.02,
            "below zero: moving the labels between treatments does better, "
            "so the feature set\ncarries no death-mode information",
            transform=lower.transAxes, fontsize=7.5, color="dimgrey",
        )

    data_end = int(results["Metadata_Time"].max())
    if config.window.end_timepoint < data_end:
        axis.axvspan(
            config.window.end_timepoint, data_end, color="grey", alpha=0.15
        )

    # With a lower panel the shared axis is labelled there, not twice.
    label_time_axis(axis, config, label=lower is None)
    axis.set_ylabel("balanced accuracy (leave-one-well-out, 16 wells)")
    axis.set_title(
        "When does each feature set identify the death mode?\n"
        f"window: {config.window.label()}"
    )
    axis.legend(frameon=False, fontsize=9)
    fig.tight_layout()

    figures_dir = repo_root() / "4.predicting_cell_death_mode" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    out_path = figures_dir / "death_mode_over_time.png"
    fig.savefig(
        out_path,
        dpi=150,
        metadata=figure_stamp(
            config.window, "death_mode_over_time.parquet", settings_of(results)
        ),
    )
    print(f"\nWrote {describe_path(out_path)}")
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
