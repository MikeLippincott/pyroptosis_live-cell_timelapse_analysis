"""Audit every results file against the analysis window in force.

Run this before trusting a figure, and after changing the analysis window.
It answers three questions a bare parquet file cannot:

* Was this file computed under the window that is in force now?
* Was it a full run, or a coarse smoke run that looks identical?
* Is it older than the data or the code that produced it?

Usage:
    python check_results.py            # report
    python check_results.py --strict   # exit 1 if anything is stale
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils.config import load_config, repo_root  # noqa: E402
from utils.results import (  # noqa: E402
    read_figure_stamp,
    settings_of,
    window_of,
)

# A time step above this is a smoke run, not a full one. Module 4's figure
# is built from every 8th timepoint; every 48th gives 6 points and a curve
# that looks finished but is not.
SMOKE_TIME_STEP = 16

# A one-sided Wilcoxon over n paired timepoints cannot return a p-value
# below 1/2**n, so at 6 timepoints the floor is 0.016 and at 5 it is 0.031.
# A cross-check run too coarsely therefore reports a non-significant
# p-value for an effect that is there, which reads as a negative result
# rather than as too little data. That happened: intensity_across_channels
# at a time step of 12 gave 6 timepoints and p = 0.078 for an effect that
# is p = 0.001 at a step of 4.
MIN_TIMEPOINTS_FOR_P = 8

# Averaging too few block shuffles makes the grouping floor UNRELIABLE.
# Measured directly, 12 estimates at each shuffle count on the same data:
#
#   shuffles   mean floor   spread (sd)
#          3        0.781         0.055
#          5        0.773         0.041
#         10        0.789         0.032
#         15        0.787         0.029
#         30        0.780         0.023
#
# The mean barely moves: against the 30-shuffle reference the bias is
# +0.001, -0.007, +0.009, +0.006. The SPREAD is what shrinks, from 0.055
# to 0.023. So a thin estimate is not systematically low, it is noisy, and
# a gain computed from one can be wrong by about 0.05 in EITHER direction.
#
# An earlier version of this comment said few shuffles UNDERESTIMATE the
# floor and inflate every gain. That came from a single pair of runs, 3
# shuffles giving 0.478 against 15 giving 0.524, a difference of 0.046
# which is less than one standard deviation at 3 shuffles. One draw from a
# wide distribution was mistaken for a bias.
#
# The threshold stands, for the corrected reason.
MIN_BLOCK_SHUFFLES = 10


def find_results() -> list[Path]:
    """Return every results parquet in the repository, sorted."""
    return sorted(repo_root().glob("*/results/*.parquet"))


def describe(path: Path, wanted: tuple[int, int]) -> tuple[str, list[str]]:
    """Check one results file.

    Args:
        path: The results file.
        wanted: The inclusive window in force.

    Returns:
        A status of "ok", "aside", "stale" or "unstamped", and the notes
        found. "aside" is a deliberate run under another window, which is
        not a mistake and must not read as one.
    """
    frame = pd.read_parquet(path)
    found = window_of(frame)
    if found is None:
        return "unstamped", [
            "no window stamp, so it cannot be checked; re-run its module"
        ]

    problems: list[str] = []
    source = str(frame.get("Meta_window_source", pd.Series([""])).iloc[0])
    deliberate = "--max-timepoint" in source

    if found != wanted and not deliberate:
        problems.append(
            f"computed under timepoints {found[0]}-{found[1]}, "
            f"but {wanted[0]}-{wanted[1]} is in force"
        )

    settings = settings_of(frame)
    step = settings.get("time_step")
    count = settings.get("n_timepoints")
    if count is None:
        # Not every results file scores per timepoint; only check those
        # that recorded how many they used.
        pass
    elif isinstance(count, int) and count < MIN_TIMEPOINTS_FOR_P:
        problems.append(
            f"only {count} timepoints, below {MIN_TIMEPOINTS_FOR_P}: a "
            f"one-sided Wilcoxon over {count} pairs cannot go below "
            f"p = {1 / 2 ** count:.3f}, so any non-significant p-value here "
            "means too little data rather than no effect"
        )
    if isinstance(step, int) and step > SMOKE_TIME_STEP:
        problems.append(
            f"time_step={step} is a smoke run, too coarse to publish"
        )
    shuffles = settings.get("block_shuffles")
    if isinstance(shuffles, int) and shuffles < MIN_BLOCK_SHUFFLES:
        problems.append(
            f"block_shuffles={shuffles}, below {MIN_BLOCK_SHUFFLES}: too few "
            "to pin the grouping floor, so every gain in this file is "
            "unreliable by roughly 0.05 in either direction (measured "
            "spread at 3 shuffles; the estimate is noisy, not biased)"
        )
    if not settings:
        problems.append("no settings stamp, so the resolution is unknown")

    if deliberate and found != wanted:
        return "aside", [
            f"a deliberate run under timepoints {found[0]}-{found[1]}, "
            "not the window in force; this is expected"
        ] + problems

    return ("stale" if problems else "ok"), problems


def find_json_results() -> list[Path]:
    """Return every JSON results file in the repository, sorted."""
    return sorted(repo_root().glob("*/results/*.json"))


def describe_json(path: Path, wanted: tuple[int, int]) -> tuple[str, list[str]]:
    """Check one JSON results file against the window in force.

    Args:
        path: The JSON file.
        wanted: The inclusive window in force.

    Returns:
        (status, problems).

    These carry the two most-quoted result sets here, module 4's headline
    accuracies and module 1's photobleaching fits, and went unaudited
    while twelve lesser parquet files were checked every run. Module 4's
    recorded no window at all.
    """
    import json as _json

    from utils.results import json_window

    found = json_window(path)
    if found is None:
        return "OLD", ["no window stamp, so it cannot be checked; re-run its module"]

    problems = []
    if found != wanted:
        problems.append(
            f"computed over timepoints {found[0]}-{found[1]}, "
            f"but {wanted[0]}-{wanted[1]} is in force"
        )

    notes = []

    # A permutation p-value cannot fall below 1/(repeats + 1). When every
    # reported p sits exactly there, the test has said "better than every
    # shuffle I tried" and nothing more precise. Reading 0.0476 as a
    # measured value just under 0.05 would be wrong in both directions:
    # the true p may be far smaller, and the evidence may be far thinner.
    try:
        with path.open(encoding="utf-8") as handle:
            payload = _json.load(handle)
    except (OSError, ValueError):
        return ("stale" if problems else "ok"), problems

    settings = payload.get("_meta", {}).get("settings") or {}

    # The same smoke-run guard the parquet files get. A coarse time step
    # here is exactly as unpublishable as it is there, and leaving it out
    # meant a step-48 run of the module's headline passed as an aside.
    step = settings.get("time_step")
    if isinstance(step, int) and step > SMOKE_TIME_STEP:
        problems.append(
            f"time_step={step} is a smoke run, too coarse to publish"
        )

    repeats = settings.get("null_repeats")
    if isinstance(repeats, int) and repeats > 0:
        floor = 1.0 / (repeats + 1)
        at_floor = [
            name
            for name, body in payload.items()
            if isinstance(body, dict)
            and isinstance(body.get("null_p_value"), (int, float))
            and abs(body["null_p_value"] - floor) < 1e-9
        ]
        if at_floor:
            notes.append(
                f"every p-value for {', '.join(sorted(at_floor))} is "
                f"{floor:.4f}, which is 1/({repeats}+1), the smallest a "
                f"{repeats}-shuffle permutation test can report. It means "
                "'beat every shuffle', not 'p just under 0.05'. Raise "
                "--null-repeats to measure it"
            )

    if problems:
        return "stale", problems + notes
    if notes:
        # Not stale: the window is right and the number is correct, just
        # imprecise. Saying so beats blocking the pipeline over it, since
        # the per-well table it describes is already documented as
        # saturating at 1.000 and is not the module's headline.
        return "aside", notes
    return "ok", []


def find_figures() -> list[Path]:
    """Return every figure in the repository, sorted."""
    return sorted(repo_root().glob("*/figures/*.png"))


def describe_figure(path: Path, wanted: tuple[int, int]) -> tuple[str, list[str]]:
    """Check one figure against the window in force.

    A figure is a build artifact of a results file, and it carries no stamp
    unless one was saved into it. A plot rebuilt from coarse results looks
    exactly like one rebuilt from good results, and the file's modification
    time does not help: re-running a plot script touches the figure whether
    or not anything changed.

    Args:
        path: The figure.
        wanted: The inclusive window in force.

    Returns:
        A status and the notes found.
    """
    stamp = read_figure_stamp(path)
    if not stamp:
        return "unstamped", [
            "no stamp, so it cannot be checked; re-run the plot script"
        ]

    problems: list[str] = []
    found = (int(stamp["window_start"]), int(stamp["window_end"]))
    if found != wanted:
        problems.append(
            f"drawn from timepoints {found[0]}-{found[1]}, "
            f"but {wanted[0]}-{wanted[1]} is in force"
        )

    import json

    settings = json.loads(stamp.get("results_settings") or "{}")
    step = settings.get("time_step")
    if isinstance(step, int) and step > SMOKE_TIME_STEP:
        problems.append(
            f"drawn from a smoke run (time_step={step}), not publishable"
        )

    # A figure can match the window and still predate the results it
    # plots: regenerate a results file without redrawing, and the figure
    # shows the old numbers while passing every other check here. The
    # stamp already records when the figure was drawn and which file it
    # came from, so the comparison costs nothing.
    drawn_at = stamp.get("drawn_at")
    source_name = stamp.get("results_source")
    if drawn_at and source_name:
        written_at = None
        for candidate in repo_root().glob(f"*/results/{source_name}"):
            if candidate.suffix == ".parquet":
                try:
                    frame = pd.read_parquet(candidate, columns=["Meta_written_at"])
                    written_at = str(frame["Meta_written_at"].iloc[0])
                except Exception:
                    written_at = None
            else:
                try:
                    with candidate.open(encoding="utf-8") as handle:
                        meta = json.load(handle).get("_meta") or {}
                    written_at = meta.get("written_at")
                except (OSError, ValueError):
                    written_at = None
            break
        if written_at and str(drawn_at) < str(written_at):
            problems.append(
                f"drawn at {drawn_at}, before {source_name} was written at "
                f"{written_at}, so it plots superseded numbers; re-run its "
                "plot script"
            )

    return ("stale" if problems else "ok"), problems


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 when any results file is stale or unstamped.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Audit every results file."""
    args = parse_args(argv)
    config = load_config()
    wanted = (config.window.start_timepoint, config.window.end_timepoint)

    print(f"Window in force: {config.window.label()}\n")

    files = find_results()
    if not files:
        print("No results files yet. Run: bash run_all.sh")
        return 0

    worst = "ok"
    for path in files:
        status, problems = describe(path, wanted)
        if status in {"stale", "unstamped"} and worst == "ok":
            worst = status
        marker = {
            "ok": "ok   ",
            "aside": "aside",
            "stale": "STALE",
            "unstamped": "OLD  ",
        }[status]
        print(f"  {marker} {path.relative_to(repo_root())}")
        for problem in problems:
            print(f"         {problem}")

    json_results = find_json_results()
    if json_results:
        print("\nJSON results")
        for path in json_results:
            status, problems = describe_json(path, wanted)
            if status in {"stale", "OLD"} and worst == "ok":
                worst = "stale" if status == "stale" else "unstamped"
            marker = {
                "ok": "ok   ",
                "aside": "aside",
                "stale": "STALE",
                "OLD": "OLD  ",
            }[status]
            print(f"  {marker} {path.relative_to(repo_root())}")
            for problem in problems:
                print(f"         {problem}")

    figures = find_figures()
    if figures:
        print("\nFigures")
        for path in figures:
            status, problems = describe_figure(path, wanted)
            if status in {"stale", "unstamped"} and worst == "ok":
                worst = status
            marker = {
                "ok": "ok   ",
                "stale": "STALE",
                "unstamped": "OLD  ",
            }[status]
            print(f"  {marker} {path.relative_to(repo_root())}")
            for problem in problems:
                print(f"         {problem}")

    print()
    if worst == "ok":
        print("Every results file and figure matches the window in force.")
        return 0

    print(
        "Some results do not describe the window in force. Re-run the "
        "modules above, or: bash run_all.sh"
    )
    return 1 if args.strict else 0


if __name__ == "__main__":
    raise SystemExit(main())
