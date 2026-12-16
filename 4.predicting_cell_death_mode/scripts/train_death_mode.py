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

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from utils.config import load_config, repo_root  # noqa: E402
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


def build_model(seed: int) -> object:
    """Return the classifier.

    Logistic regression is chosen over a stronger model on purpose: which
    features carry the death-mode signal is a scientific question, and a
    linear model names them. With roughly 1,300 features and 11 training
    wells, strong regularization is essential.

    Args:
        seed: Random seed.

    Returns:
        A scikit-learn pipeline that scales then classifies.
    """
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            # alpha is the regularization strength in scikit-learn 1.7 and
            # later, replacing the inverse C. 100 is strong, which is needed
            # when roughly 1,300 features are fitted on 16 wells.
            alpha=100.0,
            l1_ratio=0.0,  # ridge: keep every feature, shrink them all
            max_iter=2000,
            class_weight="balanced",
            random_state=seed,
        ),
    )


def cross_validate_by_well(
    frame: pd.DataFrame,
    features: list[str],
    label_column: str,
    group_column: str,
    seed: int,
) -> tuple[float, pd.DataFrame, list[str]]:
    """Score the model with leave-one-well-out cross validation.

    Leaving out a whole well at a time is the strictest split available here:
    the model never sees any timepoint of the well it is scored on.

    Args:
        frame: Labelled rows.
        features: Feature columns to train on.
        label_column: Column holding the death mode.
        group_column: Column holding the well.
        seed: Random seed.

    Returns:
        The balanced accuracy, the confusion matrix as a dataframe, and the
        class order of that matrix.
    """
    X = frame[features].to_numpy(dtype=float)
    y = frame[label_column].to_numpy()
    groups = frame[group_column].to_numpy()

    predictions = np.empty_like(y)
    for train_index, test_index in LeaveOneGroupOut().split(X, y, groups):
        model = build_model(seed)
        model.fit(X[train_index], y[train_index])
        predictions[test_index] = model.predict(X[test_index])

    classes = sorted(set(y))
    matrix = confusion_matrix(y, predictions, labels=classes)
    matrix_frame = pd.DataFrame(matrix, index=classes, columns=classes)
    return float(balanced_accuracy_score(y, predictions)), matrix_frame, classes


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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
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
        accuracy, matrix, classes = cross_validate_by_well(
            labelled,
            feature_list,
            "Metadata_death_mode",
            "Metadata_Well",
            args.seed,
        )
        chance = 1.0 / len(classes)
        print(f"Balanced accuracy (leave-one-well-out): {accuracy:.3f}")
        print(f"  chance is {chance:.3f} with {len(classes)} classes")
        print("Confusion matrix (rows true, columns predicted):")
        print(matrix.to_string())

        held_out_predictions = predict_held_out(
            labelled, held_out, feature_list, "Metadata_death_mode", args.seed
        )
        print("\nHeld-out treatments, mean predicted probability:")
        print(held_out_predictions.round(3).to_string())

        summary[name] = {
            "n_features": len(feature_list),
            "balanced_accuracy": accuracy,
            "chance": chance,
            "confusion_matrix": matrix.to_dict(),
            "held_out_predictions": held_out_predictions.round(4).to_dict(),
        }

    results_dir = repo_root() / "4.predicting_cell_death_mode" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / "death_mode_results.json"
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(f"\nWrote {out_path.relative_to(repo_root())}")

    print("\nBalanced accuracy by feature set")
    for name, values in sorted(
        summary.items(), key=lambda item: -item[1]["balanced_accuracy"]
    ):
        print(
            f"  {name:<24}{values['balanced_accuracy']:.3f} "
            f"({values['n_features']} features)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
