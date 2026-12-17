"""Build the first-pass train/test split and write it to config/.

The split is by well, so every module uses the same one. Running this script
again with the same seed rewrites the same split.

Run:
    python 0.download_data/scripts/make_split.py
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


from utils.results import describe_path  # noqa: E402
from utils.config import load_config, repo_root  # noqa: E402
from utils.data_loading import TREATMENT_COLUMNS, load_profiles  # noqa: E402
from utils.labels import add_treatment_columns, summarize_labels  # noqa: E402
from utils.splits import make_well_split  # noqa: E402

SPLIT_FILE_NAME = "well_split.json"

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument(
        "--test-wells-per-treatment",
        type=int,
        default=1,
        help=(
            "How many wells of each labelled treatment to hold back. With 3 "
            "wells per treatment, 1 is the largest value that still leaves 2 "
            "wells to train on."
        ),
    )
    return parser.parse_args(argv)

def main(argv: list[str] | None = None) -> int:
    """Build the split and report what is in it."""
    args = parse_args(argv)
    config = load_config()

    # Only the treatment metadata is needed, so no features are read.
    # apply_window=False: the split assigns WELLS, and which timepoints are
    # in the window has no bearing on which wells exist. Applying it would
    # make the split silently depend on the window, so that narrowing the
    # window could reshuffle train and test.
    frame = load_profiles(
        config,
        columns=list(TREATMENT_COLUMNS),
        apply_window=False,
    )
    frame = add_treatment_columns(frame)

    summary = summarize_labels(frame)
    print(f"Wells total:   {frame['Metadata_Well'].nunique()}")
    print(f"  trainable:   {summary.trainable_wells}")
    print(f"  held out:    {summary.held_out_wells}")
    print("\nWells per death-mode label")
    for label, count in sorted(summary.per_label.items()):
        print(f"  {label:<12} {count}")

    print("\nWells per treatment")
    for treatment, count in sorted(summary.per_treatment.items()):
        print(f"  {treatment:<22} {count}")

    split = make_well_split(
        frame,
        seed=args.seed,
        test_wells_per_treatment=args.test_wells_per_treatment,
    )
    print(f"\nTrain wells ({len(split.train)}):    {', '.join(split.train)}")
    print(f"Test wells ({len(split.test)}):      {', '.join(split.test)}")
    print(f"Held-out wells ({len(split.held_out)}): {', '.join(split.held_out)}")

    path = split.to_json(repo_root() / "config" / SPLIT_FILE_NAME)
    print(f"\nWrote {describe_path(path)}")
    print(
        "This split is a FIRST PASS. Change the labels in utils/labels.py or "
        "the seed, then re-run."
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
