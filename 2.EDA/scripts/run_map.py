"""Mean average precision (mAP) over time, per feature set.

This is the quantitative test of the hypothesis. Four curves are computed on
the same wells and the same timepoints, differing only in which features they
see:

    hci             ChromaLIVE 488 + 640 + NucleoLive
    single_marker   SYTOX Green, the live/dead label
    shape           shape features only, a sanity baseline
    all             every feature

If the HCI curve rises before the SYTOX curve, the HCI stains detect the
treatment response earlier. If the HCI curve reaches a higher value, they
detect it more reproducibly.

Run:
    python 2.EDA/scripts/run_map.py --time-step 8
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

import pandas as pd


from utils.config import load_config, repo_root  # noqa: E402
from utils.results import describe_path, resolve_output, write_results  # noqa: E402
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

#: Feature sets to compare, in the order they are reported.
FEATURE_SETS = ("hci", "single_marker", "shape", "all")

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
        "--profile",
        default="normalized",
        choices=["normalized", "feature_selected"],
        help=(
            "Which profile file to read. Default is normalized, because it "
            "holds 465 features per channel evenly, so no feature set wins "
            "on feature count alone."
        ),
    )
    parser.add_argument(
        "--time-step",
        type=int,
        default=8,
        help=(
            "Score every Nth timepoint. Neighbouring timepoints are nearly "
            "identical, so 8 keeps the curve shape and runs far faster."
        ),
    )
    parser.add_argument(
        "--null-size",
        type=int,
        default=200,
        help="Permutations used to build the null distribution.",
    )
    parser.add_argument(
        "--feature-sets",
        nargs="+",
        default=list(FEATURE_SETS),
        help="Which feature sets to score.",
    )
    return parser.parse_args(argv)

def main(argv: list[str] | None = None) -> int:
    """Compute the mAP curves and write them to results/."""
    args = parse_args(argv)
    config = load_config()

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

    # Remove features that cannot separate wells, before the feature sets are
    # built, so every set is counted and compared on usable features only.
    frame, features = drop_degenerate_features(frame, features)
    sets = feature_sets(config, features)

    print("\nFeature sets")
    for name in args.feature_sets:
        print(f"  {name:<16} {len(sets[name]):>5} features")

    # Collapse the 4 fields of view into one row per well, because the FOVs
    # within a well are not independent replicates.
    well_level = aggregate_fovs(frame, features)
    well_level = add_treatment_columns(well_level)
    print(
        f"\nWell-level rows: {len(well_level)} "
        f"({well_level['Metadata_Well'].nunique()} wells x "
        f"{well_level['Metadata_Time'].nunique()} timepoints)"
    )

    # Imported here so the import cost is paid only when the script runs.
    from utils.metrics import map_over_time  # noqa: PLC0415

    curves: list[pd.DataFrame] = []
    for name in args.feature_sets:
        feature_list = sets[name]
        if not feature_list:
            print(f"\n{name}: no features, skipped")
            continue
        print(f"\nScoring {name} ({len(feature_list)} features) ...")
        curve = map_over_time(
            well_level,
            feature_list,
            time_step=args.time_step,
            null_size=args.null_size,
        )
        curve["feature_set"] = name
        curves.append(curve)

        overall = curve["mean_average_precision"].mean()
        print(f"  mean mAP across time: {overall:.3f}")

    results = pd.concat(curves, ignore_index=True)
    results_dir = repo_root() / "2.EDA" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = resolve_output(args.output, results_dir / "map_over_time.parquet")
    write_results(
        results,
        out_path,
        config.window,
        settings={
            "time_step": args.time_step,
            "null_size": args.null_size,
            "profile": args.profile,
        },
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
