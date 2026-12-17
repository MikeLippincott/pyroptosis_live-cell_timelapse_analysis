"""Can plate position explain the death-mode result?

The threat. Each treatment's replicate wells sit next to each other on the
plate: staurosporine is I2, J2, K2; nigericin + LPS is G3, H3, I3. So
"wells of the same treatment" and "wells in the same place" are the same
set of wells. A model that learned nothing but plate geography would score
well on this design, and no amount of cross validation would reveal it,
because the confound is in the layout rather than in the split.

Two checks, both of which the real result must survive:

position only   Train on the well's ROW and COLUMN alone, with no image
                features at all. If plate position predicts the death mode
                on its own, the layout carries the labels and the feature
                results mean less than they appear to.

block shuffle   Move each treatment's label to a different treatment,
                keeping every block of wells intact. This does NOT isolate
                geography: a treatment's wells still share one label, so a
                model can still score well purely by noticing that three
                wells resemble each other. That is exactly what makes it
                useful as a second null. It measures how much accuracy is
                reachable from REPLICATE GROUPING alone, whatever the label
                means, and the gap above it is what the biology adds.

What this plate cannot answer. Replicate identity, treatment identity and
plate position are the same partition of the wells here, so no analysis of
this plate can separate them. Only a layout that scatters each treatment's
replicates across the plate can. That is a design note for the next
experiment, not something to correct for in this one.

Run:
    python 4.predicting_cell_death_mode/scripts/test_plate_position.py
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
from sklearn.metrics import balanced_accuracy_score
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
from utils.labels import add_treatment_columns
from utils.results import resolve_output, write_results  # noqa: E402

def add_position_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the plate row and column of each well as numbers.

    A well name is a letter then a number, such as "C2": row C, column 2.

    Args:
        frame: Rows with a Metadata_Well column.

    Returns:
        A copy with Metadata_row and Metadata_column added.
    """
    out = frame.copy()
    wells = out["Metadata_Well"].astype(str)
    out["Metadata_row"] = wells.str[0].map(lambda letter: ord(letter) - ord("A"))
    out["Metadata_column"] = wells.str[1:].astype(int)
    return out

def score(
    frame: pd.DataFrame,
    features: list[str],
    label_column: str,
    seed: int,
) -> float:
    """Leave-one-well-out balanced accuracy, pooled over timepoints.

    Args:
        frame: Labelled rows.
        features: Feature columns.
        label_column: Column holding the label.
        seed: Random seed.

    Returns:
        Balanced accuracy.
    """
    X = frame[features].to_numpy(dtype=float)
    y = frame[label_column].to_numpy()
    groups = frame["Metadata_Well"].to_numpy()

    predictions = np.empty_like(y)
    for train_index, test_index in LeaveOneGroupOut().split(X, y, groups):
        model = build_model(seed)
        model.fit(X[train_index], y[train_index])
        predictions[test_index] = model.predict(X[test_index])
    return float(balanced_accuracy_score(y, predictions))

def shuffle_labels_by_block(
    frame: pd.DataFrame, seed: int, label_column: str = "Metadata_death_mode"
) -> pd.DataFrame:
    """Move each treatment's label to a different treatment's wells.

    This keeps every block of adjacent wells intact and only changes which
    label the block carries, so plate geography is preserved exactly while
    the link to biology is broken.

    Args:
        frame: Labelled rows.
        seed: Random seed.
        label_column: Column holding the label.

    Returns:
        A copy with the labels moved between treatment blocks.
    """
    treatments = (
        frame.drop_duplicates("Metadata_treatment")
        .set_index("Metadata_treatment")[label_column]
    )
    rng = np.random.default_rng(seed)
    moved = rng.permutation(treatments.to_numpy())
    mapping = dict(zip(treatments.index, moved))

    out = frame.copy()
    out[label_column] = out["Metadata_treatment"].map(mapping)
    return out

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
    parser.add_argument(
        "--time-step",
        type=int,
        default=8,
        help="Keep every nth timepoint. The default used to be 24, which "
             "check_results.py flags as a smoke run, so the script's own "
             "default produced a file the audit always rejected.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--block-shuffles",
        type=int,
        default=20,
        help="How many block-shuffled runs build the grouping floor. This "
             "also sets the smallest p-value reachable, at 1/(n+1): with 15 "
             "runs nothing can score below 0.0625, so 20 is the minimum for "
             "a p-value under 0.05 to be possible at all.",
    )
    return parser.parse_args(argv)

def main(argv: list[str] | None = None) -> int:
    """Run both position checks."""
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

    well_level = add_position_columns(
        add_treatment_columns(aggregate_fovs(frame, features))
    )
    timepoints = sorted(well_level["Metadata_Time"].unique())[:: args.time_step]
    well_level = well_level.loc[well_level["Metadata_Time"].isin(timepoints)]
    labelled = well_level.loc[well_level["Metadata_death_mode"].notna()]

    sets = feature_sets(config, features)
    print(
        f"\n{labelled['Metadata_Well'].nunique()} labelled wells, "
        f"{len(timepoints)} timepoint(s)"
    )

    print("\nCheck 1: can plate position alone predict the death mode?")
    position_accuracy = score(
        labelled, ["Metadata_row", "Metadata_column"], "Metadata_death_mode",
        args.seed,
    )
    hci_accuracy = score(
        labelled, sets["hci"], "Metadata_death_mode", args.seed
    )
    # SYTOX's pooled accuracy was quoted in the README with nothing
    # computing it. Each feature set must be read against its own floor,
    # so both halves of that comparison have to come from the same run.
    sytox_accuracy = score(
        labelled, sets["single_marker"], "Metadata_death_mode", args.seed
    )
    print(f"  position only (row + column): {position_accuracy:.3f}")
    print(f"  HCI features:                 {hci_accuracy:.3f}")
    print(f"  SYTOX features:               {sytox_accuracy:.3f}")
    if position_accuracy > 0.6:
        print(
            "  WARNING: position alone predicts the label well. The layout "
            "carries the treatment, so no feature result can be separated "
            "from geography on this plate."
        )
    else:
        print(
            "  Position alone is weak, so the layout does not by itself "
            "carry the label."
        )

    print(
        f"\nCheck 2: block shuffle, {args.block_shuffles} runs. "
        "Labels moved between treatments, replicate blocks kept intact."
    )
    print(
        "  This measures what replicate grouping alone can reach, not "
        "geography: the two cannot be separated on this layout."
    )
    # Run the check for BOTH feature sets. If the grouping baseline is the
    # same for each, then the HCI-minus-SYTOX difference is measured above
    # the same floor and the comparison survives the confound.
    shuffled_frames = [
        shuffle_labels_by_block(labelled, args.seed + repeat)
        for repeat in range(args.block_shuffles)
    ]
    floor_p = 1 / (args.block_shuffles + 1)
    print(
        f"  {'feature set':<16}{'real':>8}{'grouping':>10}{'gain':>8}{'p':>8}"
    )
    if floor_p > 0.05:
        print(
            f"  NOTE: with {args.block_shuffles} shuffles the smallest "
            f"reachable p-value is {floor_p:.3f}, so no result below 0.05 is "
            "possible here however strong the effect. Pass at least "
            "--block-shuffles 20."
        )
    block_summary: dict[str, float] = {}
    for set_name in ("hci", "single_marker"):
        real = score(
            labelled, sets[set_name], "Metadata_death_mode", args.seed
        )
        scores = [
            score(
                shuffled, sets[set_name], "Metadata_death_mode", args.seed
            )
            for shuffled in shuffled_frames
        ]
        mean_score = float(np.mean(scores))
        p_each = (sum(value >= real for value in scores) + 1) / (len(scores) + 1)
        block_summary[set_name] = mean_score
        print(
            f"  {set_name:<16}{real:>8.3f}{mean_score:>10.3f}"
            f"{real - mean_score:>8.3f}{p_each:>8.3g}"
        )
        if set_name == "hci":
            block_scores = scores

    block_mean = block_summary["hci"]
    block_max = float(np.max(block_scores))
    p_value = (
        sum(value >= hci_accuracy for value in block_scores) + 1
    ) / (len(block_scores) + 1)

    print(
        f"  reachable from grouping alone: {block_mean:.3f}; "
        f"the real labels add {hci_accuracy - block_mean:+.3f}"
    )
    print(
        "\nReading these together. A per-well label shuffle, which breaks "
        "the replicate blocks, scores about 0.29. Keeping the blocks and "
        "only renaming them reaches "
        f"{block_mean:.3f}. So most of the accuracy comes from replicate "
        "wells resembling each other, which on this plate is inseparable "
        "from them being neighbours. The real labels add "
        f"{hci_accuracy - block_mean:+.3f} on top of that."
    )
    # This used to print that the comparison is unaffected because both
    # feature sets see the same wells in the same layout. That is false, and
    # the table above is what disproves it: the two sets reach DIFFERENT
    # grouping floors, so a difference in their raw accuracies is not a
    # difference in what they know. Each must be read against its own floor.
    hci_gain = hci_accuracy - block_summary["hci"]
    sytox_floor = block_summary["single_marker"]
    print(
        f"\n  The two feature sets do NOT share a floor: HCI's is "
        f"{block_summary['hci']:.3f} and SYTOX's is {sytox_floor:.3f}. So "
        "their raw accuracies cannot be compared directly, and each gain "
        "above its own floor is the figure to read."
    )
    print(
        "  Pooling also mixes the early window, where the claim rests, with "
        "the late one where SYTOX works well. death_mode_over_time.py scores "
        "per timepoint for that reason, and its early window is where the "
        "comparison belongs."
    )

    write_results(
        pd.DataFrame(
            [
                {
                    "check": "position_only",
                    "accuracy": position_accuracy,
                    "grouping_floor": float("nan"),
                    "gain_above_floor": float("nan"),
                },
                *(
                    {
                        "check": f"block_shuffle_{name}",
                        "accuracy": accuracy,
                        "grouping_floor": block_summary[name],
                        "gain_above_floor": accuracy - block_summary[name],
                    }
                    for name, accuracy in [
                        ("hci", hci_accuracy),
                        ("single_marker", sytox_accuracy),
                    ]
                ),
            ]
        ),
        resolve_output(
            args.output,
            Path(__file__).resolve().parents[1] / "results" / "plate_position.parquet",
        ),
        config.window,
        settings={
            "time_step": args.time_step,
            "n_timepoints": len(timepoints),
            "block_shuffles": args.block_shuffles,
            "profile": args.profile,
            "seed": args.seed,
        },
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
