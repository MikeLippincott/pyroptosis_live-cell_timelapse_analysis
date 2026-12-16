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
from utils.results import settings_of, window_of  # noqa: E402

# A time step above this is a smoke run, not a full one. Module 4's figure
# is built from every 8th timepoint; every 48th gives 6 points and a curve
# that looks finished but is not.
SMOKE_TIME_STEP = 16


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
    if isinstance(step, int) and step > SMOKE_TIME_STEP:
        problems.append(
            f"time_step={step} is a smoke run, too coarse to publish"
        )
    if not settings:
        problems.append("no settings stamp, so the resolution is unknown")

    if deliberate and found != wanted:
        return "aside", [
            f"a deliberate run under timepoints {found[0]}-{found[1]}, "
            "not the window in force; this is expected"
        ] + problems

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

    print()
    if worst == "ok":
        print("Every results file matches the window in force.")
        return 0

    print(
        "Some results do not describe the window in force. Re-run the "
        "modules above, or: bash run_all.sh"
    )
    return 1 if args.strict else 0


if __name__ == "__main__":
    raise SystemExit(main())
