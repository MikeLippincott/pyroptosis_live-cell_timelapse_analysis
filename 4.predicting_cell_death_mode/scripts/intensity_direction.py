"""Which way does CL640 intensity move, and is any one feature diagnostic?

The mechanistic question. intensity_across_channels.py localized the early
pyroptosis signal to CL640's 39 intensity features. If one of them moved in
an interpretable direction, that would be a sentence to check against the
dye's documented behaviour rather than a classifier result.

In aggregate the pattern is coherent. Pyroptosis minus control over the
clean window, in SD units, averaged across compartments:

    LowerQuartileIntensity   +0.27        MassDisplacement   -0.16
    MedianIntensity          +0.24        StdIntensity       -0.09
    MeanIntensityEdge        +0.18        MaxIntensity       -0.08
    MADIntensity             +0.17
    IntegratedIntensity      +0.03

The low end and middle of each cell's intensity distribution rise while its
maximum and spread fall, and total integrated intensity barely moves. That
reads as the CL640 signal becoming more UNIFORM within a cell rather than
accumulating or leaving: dim regions brighten, bright peaks flatten.

But no single feature is diagnostic. Checked well by well, the six
pyroptosis wells and four controls OVERLAP on every feature tested,
including the three largest movers. The classifier's +0.262 comes from
combining 39 features, not from any one of them separating the classes.

So this does not yield a single measurement to take to the bench. The
signal is genuinely multivariate, the per-feature shifts are 0.2 to 0.35 SD,
and these mean differences are NOT floor-corrected, unlike the gain numbers
the other scripts report: a mean difference between blocked treatment
groups can carry plate position, and nothing here removes it.

What it does say is which direction to look: the shape of the intensity
distribution within cells, not the total. Testing that properly wants
single-cell distributions rather than well aggregates, which module 0
deliberately does not download.

Run:
    python 4.predicting_cell_death_mode/scripts/intensity_direction.py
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
import collections
import sys
from pathlib import Path

import numpy as np
import pandas as pd


from utils.config import load_config  # noqa: E402
from utils.data_loading import (  # noqa: E402
    TREATMENT_COLUMNS,
    aggregate_fovs,
    drop_degenerate_features,
    feature_columns,
    list_columns,
    load_profiles,
)
from utils.labels import add_treatment_columns  # noqa: E402
from utils.results import describe_path, resolve_output, write_results  # noqa: E402

CHANNEL = "CL640"
FAMILY = "Intensity"

def measure_of(column: str) -> str:
    """The measurement a feature column reports, without compartment or channel."""
    return column.split(f"_{FAMILY}_")[1].split(f"_{CHANNEL}")[0]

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
    parser.add_argument("--max-timepoint", type=int, default=69)
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument(
        "--profile",
        default="normalized",
        help=(
            "normalized gives every channel 465 features, which is what "
            "makes a cross-channel comparison fair. feature_selected does "
            "not, so a channel difference there can be a count difference."
        ),
    )
    return parser.parse_args(argv)

def main(argv: list[str] | None = None) -> int:
    """Report the direction of movement and whether any feature separates wells."""
    args = parse_args(argv)
    config = load_config()

    all_columns = list_columns(config, "normalized")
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

    intensity = [
        c
        for c in features
        if CHANNEL in c and c.split("_")[1] == FAMILY
    ]
    labelled = well_level.loc[
        well_level["Metadata_death_mode"].isin(["pyroptosis", "control"])
    ]
    early = labelled.loc[labelled["Metadata_Time"] <= args.max_timepoint]

    difference = (
        early.loc[early["Metadata_death_mode"] == "pyroptosis", intensity].mean()
        - early.loc[early["Metadata_death_mode"] == "control", intensity].mean()
    ).sort_values()

    print(
        f"{CHANNEL} {FAMILY}, pyroptosis minus control, timepoints up to "
        f"{args.max_timepoint}, SD units"
    )
    print(
        f"  {len(difference)} features: {(difference > 0).sum()} higher in "
        f"pyroptosis, {(difference < 0).sum()} lower"
    )

    grouped = collections.defaultdict(list)
    for column, value in difference.items():
        grouped[measure_of(column)].append(value)
    print("\n  By measure, averaged across compartments:")
    rows = []
    for measure in sorted(grouped, key=lambda m: np.mean(grouped[m])):
        mean_shift = float(np.mean(grouped[measure]))
        print(f"    {mean_shift:+.2f}  {measure}")
        rows.append(
            {
                "measure": measure,
                "mean_difference_sd": mean_shift,
                "n_features": len(grouped[measure]),
                "channel": CHANNEL,
                "family": FAMILY,
            }
        )

    # A mean shift is not evidence a feature is diagnostic. Check the wells.
    print(
        f"\n  Does any of the {args.top} largest movers separate the wells?"
    )
    movers = list(difference.head(args.top).index) + list(
        difference.tail(args.top).index
    )
    separating = []
    for column in movers:
        per_well = early.groupby(["Metadata_Well", "Metadata_death_mode"])[
            column
        ].mean()
        pyroptosis = per_well.xs("pyroptosis", level="Metadata_death_mode")
        control = per_well.xs("control", level="Metadata_death_mode")
        complete = (
            pyroptosis.min() > control.max() or pyroptosis.max() < control.min()
        )
        if complete:
            separating.append(column)
    print(
        f"    {len(separating)} of {len(movers)} separate the "
        f"{pyroptosis.size} pyroptosis wells from the {control.size} controls "
        "completely."
    )
    if not separating:
        print(
            "    None do. The classifier's advantage comes from combining the "
            "39 features, not from any one being diagnostic, so there is no "
            "single measurement here to take to the bench."
        )
    for row in rows:
        row["n_separating_wells_completely"] = len(separating)
    out = write_results(
        pd.DataFrame(rows),
        resolve_output(args.output, Path(__file__).resolve().parents[1] / "results" / "intensity_direction.parquet"),
        config.window,
        {
            "max_timepoint": args.max_timepoint,
            "top": args.top,
            "profile": args.profile,
            "channel": CHANNEL,
            "family": FAMILY,
            "floor_corrected": False,
        },
    )
    print(f"\n  Wrote {describe_path(out)}")

    print(
        "\n  These mean differences are NOT floor-corrected, unlike the gain "
        "numbers elsewhere in this module. A difference between blocked "
        "treatment groups can carry plate position and nothing here removes "
        "it."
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
