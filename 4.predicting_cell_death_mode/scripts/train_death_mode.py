"""Predict the death mode from HCI features, SYTOX features, or both.

This is the strongest test of the hypothesis. SYTOX reports only that a
membrane broke; it cannot say HOW a cell died. If HCI features predict the
death mode and SYTOX features do not, the claim is demonstrated rather than
argued.

Design decisions that keep the result honest:

  split by well        Rows from the same well at neighbouring timepoints are
                       nearly identical. Splitting by row would let the model
                       memorize a well and report an accuracy that does not
                       generalize.
  train on canonical   Only DMSO, nigericin + LPS and staurosporine carry a
    inducers only      confident label. UM5856 is the compound under study,
                       so labelling it would assume the answer.
  no time feature      The timepoint is withheld. With it, the model could
                       answer "it is late, so it is dead" instead of reading
                       morphology.
  matched features     Each feature set is scored on the same wells and the
                       same timepoints, so only the features differ.

Run:
    python 4.predicting_cell_death_mode/scripts/train_death_mode.py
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
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut


from utils.results import describe_path, resolve_output, write_json_results  # noqa: E402
from utils.config import load_config, repo_root  # noqa: E402
from utils.models import build_model  # noqa: E402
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

FEATURE_SETS = ("hci", "single_marker", "hci_and_single_marker", "shape")

def cross_validate_by_well(
    frame: pd.DataFrame,
    features: list[str],
    label_column: str,
    group_column: str,
    seed: int,
    shuffle_labels: bool = False,
) -> dict:
    """Score the model with leave-one-well-out cross validation.

    Leaving out a whole well at a time is the strictest split available here:
    the model never sees any timepoint of the well it is scored on.

    Two accuracies are returned, and they answer different questions:

    row accuracy   over every well x timepoint row. It looks precise, but
                   the rows of one well are not independent, so it overstates
                   how much evidence there is.
    well accuracy  each well gets ONE vote, the class predicted for most of
                   its timepoints. The well is the real unit of replication,
                   so this is the honest number. With 16 wells it moves in
                   steps of about 0.06.

    Args:
        frame: Labelled rows.
        features: Feature columns to train on.
        label_column: Column holding the death mode.
        group_column: Column holding the well.
        seed: Random seed.
        shuffle_labels: Shuffle labels BY WELL before fitting, to build a
            null. Shuffling by row would leak, because the other rows of a
            well would still carry the true label.

    Returns:
        A dict with row_accuracy, well_accuracy, the confusion matrix and
        the class order.
    """
    working = frame
    if shuffle_labels:
        # Permute the label attached to each well, keeping every row of a
        # well together. This destroys the link between features and label
        # while preserving the group structure.
        well_labels = (
            frame.drop_duplicates(group_column)
            .set_index(group_column)[label_column]
        )
        rng = np.random.default_rng(seed)
        shuffled = rng.permutation(well_labels.to_numpy())
        mapping = dict(zip(well_labels.index, shuffled))
        working = frame.copy()
        working[label_column] = working[group_column].map(mapping)

    X = working[features].to_numpy(dtype=float)
    y = working[label_column].to_numpy()
    groups = working[group_column].to_numpy()

    predictions = np.empty_like(y)
    for train_index, test_index in LeaveOneGroupOut().split(X, y, groups):
        model = build_model(seed)
        model.fit(X[train_index], y[train_index])
        predictions[test_index] = model.predict(X[test_index])

    classes = sorted(set(y))
    matrix = confusion_matrix(y, predictions, labels=classes)

    # One vote per well: the class predicted at most of its timepoints.
    per_well = pd.DataFrame(
        {"well": groups, "true": y, "predicted": predictions}
    )
    votes = per_well.groupby("well").agg(
        true=("true", "first"),
        predicted=("predicted", lambda values: values.value_counts().idxmax()),
    )

    return {
        "row_accuracy": float(balanced_accuracy_score(y, predictions)),
        "well_accuracy": float(
            balanced_accuracy_score(votes["true"], votes["predicted"])
        ),
        "confusion_matrix": pd.DataFrame(matrix, index=classes, columns=classes),
        "classes": classes,
        "well_votes": votes,
    }

def evaluate_on_test_wells(
    labelled: pd.DataFrame, features: list[str], seed: int
) -> dict | None:
    """Train on the split's train wells and score its test wells.

    Every other measure in this module is leave-one-well-out over all 16
    labelled wells, which uses the data efficiently but leaves nothing
    untouched: a well that is held out in one fold is training data in the
    next. This is the one measure that never sees its test wells.

    It is noisy by construction, because the split holds back 5 wells over
    3 classes. Read it as a sanity check against leave-one-well-out, not as
    the headline number.

    Args:
        labelled: Labelled rows carrying Metadata_split.
        features: The feature columns.
        seed: Random seed.

    Returns:
        The test-well scores, or None when either side is empty.
    """
    train = labelled.loc[labelled["Metadata_split"] == "train"]
    test = labelled.loc[labelled["Metadata_split"] == "test"]
    if train.empty or test.empty:
        return None

    model = build_model(seed)
    model.fit(train[features].to_numpy(dtype=float), train["Metadata_death_mode"])
    predicted = model.predict(test[features].to_numpy(dtype=float))
    truth = test["Metadata_death_mode"].to_numpy()

    # Per well, take the majority vote across that well's timepoints.
    votes = (
        pd.DataFrame(
            {
                "well": test["Metadata_Well"].to_numpy(),
                "truth": truth,
                "predicted": predicted,
            }
        )
        .groupby("well")
        .agg(
            truth=("truth", "first"),
            predicted=("predicted", lambda v: v.value_counts().index[0]),
        )
    )
    return {
        "train_wells": int(train["Metadata_Well"].nunique()),
        "test_wells": int(test["Metadata_Well"].nunique()),
        "row_accuracy": float(balanced_accuracy_score(truth, predicted)),
        "well_accuracy": float(
            balanced_accuracy_score(votes["truth"], votes["predicted"])
        ),
        "per_well": {
            well: {"truth": row["truth"], "predicted": row["predicted"]}
            for well, row in votes.iterrows()
        },
    }

def predict_held_out(
    train_frame: pd.DataFrame,
    held_out_frame: pd.DataFrame,
    features: list[str],
    label_column: str,
    seed: int,
) -> pd.DataFrame:
    """Train on every labelled well and predict the held-out treatments.

    This is the result the module exists for: a model that has seen only
    canonical inducers says what UM5856 looks like.

    Args:
        train_frame: Labelled rows.
        held_out_frame: Rows whose death mode is unknown.
        features: Feature columns.
        label_column: Column holding the death mode.
        seed: Random seed.

    Returns:
        The mean predicted probability of each class, per held-out treatment.
    """
    model = build_model(seed)
    model.fit(
        train_frame[features].to_numpy(dtype=float),
        train_frame[label_column].to_numpy(),
    )
    probabilities = model.predict_proba(
        held_out_frame[features].to_numpy(dtype=float)
    )
    classes = list(model.classes_)

    out = pd.DataFrame(probabilities, columns=classes)
    out["Metadata_treatment"] = held_out_frame["Metadata_treatment"].to_numpy()
    return out.groupby("Metadata_treatment")[classes].mean()

def held_out_stability(
    train_frame: pd.DataFrame,
    held_out_frame: pd.DataFrame,
    features: list[str],
    label_column: str,
    seed: int,
) -> pd.DataFrame:
    """How much does a held-out call depend on which wells trained it?

    The call that UM5856 looks pyroptotic is the most interesting claim this
    module makes, and a single model gives it as a bare number. With 16
    labelled wells, dropping one could move it a lot. This refits the model
    once per training well left out and reports the spread.

    A call that survives every refit is worth stating. One that flips when a
    single well is dropped is an artifact of this plate.

    Args:
        train_frame: Labelled rows.
        held_out_frame: Rows whose death mode is unknown.
        features: Feature columns.
        label_column: Column holding the death mode.
        seed: Random seed.

    Returns:
        Per treatment: the top class, how often it stayed top across the
        refits, and the lowest and highest probability it took.
    """
    wells = sorted(train_frame["Metadata_Well"].unique())
    per_fit: list[pd.DataFrame] = []
    for well in wells:
        kept = train_frame.loc[train_frame["Metadata_Well"] != well]
        # A fold that loses a whole class cannot be compared with the rest.
        if kept[label_column].nunique() < train_frame[label_column].nunique():
            continue
        per_fit.append(
            predict_held_out(
                kept, held_out_frame, features, label_column, seed
            )
        )

    if not per_fit:
        return pd.DataFrame()

    stacked = pd.concat(per_fit, keys=range(len(per_fit)))
    rows = []
    for treatment, group in stacked.groupby(level=1):
        winners = group.idxmax(axis=1)
        top = winners.value_counts()
        best = str(top.index[0])
        rows.append(
            {
                "Metadata_treatment": treatment,
                "call": best,
                "agreement": float(top.iloc[0] / len(winners)),
                "p_min": float(group[best].min()),
                "p_max": float(group[best].max()),
                "n_fits": int(len(winners)),
            }
        )
    return pd.DataFrame(rows).set_index("Metadata_treatment")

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
            "Default is normalized: it holds 465 features per channel evenly, "
            "so no feature set wins on feature count alone."
        ),
    )
    parser.add_argument(
        "--time-step",
        type=int,
        default=8,
        help="Use every Nth timepoint, to keep the row count manageable.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument(
        "--null-repeats",
        type=int,
        default=20,
        help=(
            "How many shuffled-label runs build the null. Each one is a full "
            "leave-one-well-out pass, so this dominates the runtime."
        ),
    )
    parser.add_argument(
        "--match-feature-count",
        action="store_true",
        help=(
            "Subsample every feature set to the size of the smallest one, so "
            "a set cannot win by having more features."
        ),
    )
    return parser.parse_args(argv)

def main(argv: list[str] | None = None) -> int:
    """Train, cross validate and predict the held-out treatments."""
    args = parse_args(argv)
    config = load_config()

    split_path = repo_root() / "config" / "well_split.json"
    if not split_path.is_file():
        raise FileNotFoundError(
            f"{split_path} not found. Run 0.download_data/scripts/make_split.py."
        )
    split = WellSplit.from_json(split_path)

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

    # Thin the timepoints: neighbours are nearly identical, so keeping all of
    # them multiplies the rows without adding information.
    timepoints = sorted(well_level["Metadata_Time"].unique())[:: args.time_step]
    well_level = well_level.loc[well_level["Metadata_Time"].isin(timepoints)]

    labelled = well_level.loc[well_level["Metadata_death_mode"].notna()]
    held_out = well_level.loc[well_level["Metadata_death_mode"].isna()]
    print(
        f"\nLabelled rows: {len(labelled)} "
        f"({labelled['Metadata_Well'].nunique()} wells); "
        f"held out: {len(held_out)} ({held_out['Metadata_Well'].nunique()} wells)"
    )
    print("Label counts (wells):")
    for label, count in (
        labelled.drop_duplicates("Metadata_Well")["Metadata_death_mode"]
        .value_counts()
        .items()
    ):
        print(f"  {label:<12}{count}")

    sets = feature_sets(config, features)
    if args.match_feature_count:
        smallest = min(len(sets[name]) for name in FEATURE_SETS if sets[name])
        rng = np.random.default_rng(args.seed)
        sets = {
            name: (
                sorted(rng.choice(values, size=smallest, replace=False).tolist())
                if len(values) > smallest
                else values
            )
            for name, values in sets.items()
        }
        print(f"\nEvery feature set subsampled to {smallest} features.")

    summary: dict[str, dict] = {}
    for name in FEATURE_SETS:
        feature_list = sets[name]
        if not feature_list:
            continue
        print(f"\n=== {name} ({len(feature_list)} features) ===")
        scored = cross_validate_by_well(
            labelled,
            feature_list,
            "Metadata_death_mode",
            "Metadata_Well",
            args.seed,
        )
        chance = 1.0 / len(scored["classes"])
        print(
            f"Balanced accuracy: {scored['well_accuracy']:.3f} per well "
            f"(the honest unit), {scored['row_accuracy']:.3f} per row"
        )
        print(f"  chance is {chance:.3f} with {len(scored['classes'])} classes")
        print("Confusion matrix, rows (rows true, columns predicted):")
        print(scored["confusion_matrix"].to_string())

        # The split's own test wells, which no fold above kept untouched.
        test_scored = evaluate_on_test_wells(labelled, feature_list, args.seed)
        if test_scored is None:
            print(
                "  Held-out test wells: none in the split, so nothing was "
                "kept untouched."
            )
        else:
            print(
                f"  Held-out test wells "
                f"({test_scored['test_wells']} wells, trained on "
                f"{test_scored['train_wells']}): "
                f"{test_scored['well_accuracy']:.3f} per well, "
                f"{test_scored['row_accuracy']:.3f} per row"
            )
            for well, call in sorted(test_scored["per_well"].items()):
                mark = "ok " if call["truth"] == call["predicted"] else "MISS"
                print(
                    f"    {mark} {well}: {call['truth']} "
                    f"-> {call['predicted']}"
                )
            scored["held_out_test"] = test_scored

        # Shuffled-label null: the same pipeline on labels that carry no
        # information. Without it, an accuracy has nothing to be compared to.
        null_row: list[float] = []
        null_well: list[float] = []
        for repeat in range(args.null_repeats):
            null_scored = cross_validate_by_well(
                labelled,
                feature_list,
                "Metadata_death_mode",
                "Metadata_Well",
                seed=args.seed + repeat,
                shuffle_labels=True,
            )
            null_row.append(null_scored["row_accuracy"])
            null_well.append(null_scored["well_accuracy"])

        null_well_mean = float(np.mean(null_well)) if null_well else float("nan")
        null_well_max = float(np.max(null_well)) if null_well else float("nan")
        # An empirical p value: how often the null matched or beat the real
        # score. The +1 terms keep it from ever being exactly zero, which
        # would claim more certainty than a few hundred permutations give.
        p_value = (
            (sum(value >= scored["well_accuracy"] for value in null_well) + 1)
            / (len(null_well) + 1)
            if null_well
            else float("nan")
        )
        # The p-value is a permutation p, so it can only take the values
        # 1/(n+1), 2/(n+1), ... At the default of 20 repeats that means
        # 0.048, 0.095, 0.143 and nothing between: the test is effectively
        # binary, and one unlucky null run moves it from significant to
        # plainly not. Say so where the number is read.
        floor_p = 1 / (args.null_repeats + 1)
        if floor_p > 0.05:
            print(
                f"  NOTE: with {args.null_repeats} shuffled runs the smallest "
                f"reachable p-value is {floor_p:.3f}, so no result below 0.05 "
                "is possible here however strong the effect."
            )
        elif floor_p > 0.02:
            print(
                f"  NOTE: with {args.null_repeats} shuffled runs this p-value "
                f"can only be {floor_p:.3f}, {2 * floor_p:.3f}, "
                f"{3 * floor_p:.3f} and so on. The only significant value "
                "reachable is the smallest one, so a single null run matching "
                "the real score moves it to clearly non-significant. Raise "
                "--null-repeats for gradation."
            )
        print(
            f"Shuffled labels ({args.null_repeats} runs): "
            f"well accuracy {null_well_mean:.3f} mean, {null_well_max:.3f} max; "
            f"empirical p = {p_value:.3g}"
        )

        held_out_predictions = predict_held_out(
            labelled, held_out, feature_list, "Metadata_death_mode", args.seed
        )
        print("\nHeld-out treatments, mean predicted probability:")
        print(held_out_predictions.round(3).to_string())

        # A bare probability hides how much it depends on which wells
        # trained the model. Refit once per training well left out.
        stability = held_out_stability(
            labelled, held_out, feature_list, "Metadata_death_mode", args.seed
        )
        if not stability.empty:
            print(
                "\nHow stable is each call? Refit leaving out one training "
                "well at a time."
            )
            print(
                f"  {'treatment':<24}{'call':<12}{'agree':>7}"
                f"{'p range':>16}"
            )
            for treatment, row in stability.iterrows():
                flag = "" if row["agreement"] >= 0.9 else "   UNSTABLE"
                print(
                    f"  {treatment:<24}{row['call']:<12}"
                    f"{row['agreement']:>6.0%}"
                    f"{row['p_min']:>9.2f}-{row['p_max']:.2f}{flag}"
                )
            unstable = stability.loc[stability["agreement"] < 0.9]
            if not unstable.empty:
                print(
                    f"  {len(unstable)} call(s) change when a single "
                    "training well is dropped, so they describe this plate "
                    "rather than the compound."
                )

        summary[name] = {
            "n_features": len(feature_list),
            "balanced_accuracy": scored["well_accuracy"],
            "row_accuracy": scored["row_accuracy"],
            "chance": chance,
            "null_well_mean": null_well_mean,
            "null_well_max": null_well_max,
            "null_p_value": p_value,
            "confusion_matrix": scored["confusion_matrix"].to_dict(),
            "held_out_predictions": held_out_predictions.round(4).to_dict(),
            "held_out_stability": (
                stability.round(4).to_dict() if not stability.empty else {}
            ),
            # The train/test split's own score. It was computed, printed,
            # and discarded, so module 4's README quoted "5 of 5" and
            # "0.917 per row" with no file behind them. Keeping it is what
            # lets those numbers be checked against their source.
            "test_wells": test_scored,
        }

    results_dir = repo_root() / "4.predicting_cell_death_mode" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = resolve_output(
        args.output, results_dir / "death_mode_results.json"
    )
    # Stamped like every parquet here: this file carries the module's
    # headline accuracies and used to record nothing about the window it
    # ran under, so nothing could tell a current result from a stale one.
    write_json_results(
        summary,
        out_path,
        config.window,
        settings={
            "time_step": args.time_step,
            "null_repeats": args.null_repeats,
            "match_feature_count": args.match_feature_count,
            "profile": args.profile,
            "seed": args.seed,
        },
    )
    print(f"\nWrote {describe_path(out_path)}")

    print("\nBalanced accuracy by feature set (per well)")
    print(f"  {'feature set':<24}{'real':>7}{'null':>8}{'p':>9}{'n_feat':>8}")
    for name, values in sorted(
        summary.items(), key=lambda item: -item[1]["balanced_accuracy"]
    ):
        print(
            f"  {name:<24}{values['balanced_accuracy']:>7.3f}"
            f"{values['null_well_mean']:>8.3f}"
            f"{values['null_p_value']:>9.3g}"
            f"{values['n_features']:>8}"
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
