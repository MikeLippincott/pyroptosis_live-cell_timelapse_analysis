"""Mean average precision (mAP) of treatment replicates, over time.

mAP asks: when every well is ranked by how similar its profile is to one
well, how highly do that well's own replicates rank? A high value means the
treatment has a reproducible signature. Unlike a UMAP picture, it is a number
with a null distribution, so it can support a claim.

Running it per timepoint turns it into a curve: "how reproducible is this
treatment's signature at time t". Running the same curve on the HCI features
and on the SYTOX features is the direct test of the project's hypothesis,
because the curve that rises first detects the response first.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from copairs.map import average_precision, mean_average_precision

#: Columns copairs needs to build replicate pairs.
TREATMENT_COLUMN = "Metadata_treatment"
WELL_COLUMN = "Metadata_Well"

#: How profile similarity is measured.
#:
#: Cosine is the convention for image-based profiles, and it is what copairs
#: uses by default. It compares the DIRECTION of a profile and ignores its
#: LENGTH, so two wells whose features all shift by the same factor look
#: identical to it. That is usually wanted, because it removes differences in
#: overall staining brightness, but it means a purely proportional response
#: is invisible. Pass distance="euclidean" to score magnitude as well.
DEFAULT_DISTANCE = "cosine"


def average_precision_at_timepoint(
    profiles: pd.DataFrame,
    features: list[str],
    treatment_column: str = TREATMENT_COLUMN,
    well_column: str = WELL_COLUMN,
    distance: str = DEFAULT_DISTANCE,
) -> pd.DataFrame:
    """Compute average precision for every well at one timepoint.

    A positive pair is two wells of the SAME treatment. Requiring a different
    well means a well is never matched with itself, so the score measures
    reproducibility across wells rather than within one.

    Args:
        profiles: One row per well, at a single timepoint.
        features: Feature columns to compare wells on.
        treatment_column: Column naming the treatment.
        well_column: Column naming the well.
        distance: How profile similarity is measured. See DEFAULT_DISTANCE.

    Returns:
        One row per well with its average precision.

    Raises:
        ValueError: When no treatment has two or more wells, so no positive
            pair exists and average precision is undefined.
    """
    replicate_counts = profiles.groupby(treatment_column)[well_column].nunique()
    if (replicate_counts >= 2).sum() == 0:
        raise ValueError(
            "No treatment has 2 or more wells at this timepoint, so there are "
            "no replicate pairs to score."
        )

    usable = replicate_counts[replicate_counts >= 2].index
    working = profiles.loc[profiles[treatment_column].isin(usable)].copy()

    meta = working[[treatment_column, well_column]].reset_index(drop=True)
    # copairs needs a float array, not a dataframe: it calls np.isnan on it.
    feats = working[features].to_numpy(dtype=float)

    if not np.isfinite(feats).all():
        n_bad = int((~np.isfinite(feats)).sum())
        raise ValueError(
            f"{n_bad} feature value(s) are NaN or infinite. copairs cannot "
            "rank wells with missing values; drop or impute them first."
        )

    with warnings.catch_warnings():
        # copairs warns about small pair counts, which is expected here:
        # the plate has only 3 or 4 wells per treatment.
        warnings.simplefilter("ignore")
        scores = average_precision(
            meta=meta,
            feats=feats,
            pos_sameby=[treatment_column],
            pos_diffby=[well_column],
            neg_sameby=[],
            neg_diffby=[treatment_column],
            distance=distance,
            progress_bar=False,
        )
    return scores


def map_at_timepoint(
    profiles: pd.DataFrame,
    features: list[str],
    null_size: int = 1000,
    threshold: float = 0.05,
    seed: int = 0,
    treatment_column: str = TREATMENT_COLUMN,
    well_column: str = WELL_COLUMN,
    distance: str = DEFAULT_DISTANCE,
) -> pd.DataFrame:
    """Compute mAP per treatment at one timepoint, with a null test.

    The null distribution is what mAP would be if the replicate labels were
    shuffled. Without it a value of 0.6 has no meaning, because the expected
    value depends on how many replicates each treatment has.

    Args:
        profiles: One row per well, at a single timepoint.
        features: Feature columns to compare wells on.
        null_size: How many label permutations build the null.
        threshold: Significance threshold for the corrected p value.
        seed: Random seed for the permutations.
        treatment_column: Column naming the treatment.
        well_column: Column naming the well.

    Returns:
        One row per treatment with mAP, its p value and whether it passed.
    """
    scores = average_precision_at_timepoint(
        profiles, features, treatment_column, well_column, distance
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return mean_average_precision(
            scores,
            sameby=[treatment_column],
            null_size=null_size,
            threshold=threshold,
            seed=seed,
            progress_bar=False,
        )


def map_over_time(
    profiles: pd.DataFrame,
    features: list[str],
    time_column: str = "Metadata_Time",
    time_step: int = 1,
    null_size: int = 1000,
    seed: int = 0,
    distance: str = DEFAULT_DISTANCE,
) -> pd.DataFrame:
    """Compute mAP per treatment at each timepoint.

    Args:
        profiles: One row per well per timepoint.
        features: Feature columns to compare wells on.
        time_column: Column holding the timepoint.
        time_step: Score every Nth timepoint. Neighbouring timepoints are
            nearly identical, so a step above 1 saves time without losing
            shape in the curve.
        null_size: How many label permutations build the null.
        seed: Random seed.

    Returns:
        One row per treatment per scored timepoint, with a Metadata_Time
        column added to the copairs output.

    Raises:
        ValueError: When no timepoint could be scored.
    """
    timepoints = sorted(profiles[time_column].unique())[::time_step]
    results: list[pd.DataFrame] = []
    skipped: list[int] = []

    for timepoint in timepoints:
        at_time = profiles.loc[profiles[time_column] == timepoint]
        try:
            scored = map_at_timepoint(
                at_time,
                features,
                null_size=null_size,
                seed=seed,
                distance=distance,
            )
        except ValueError as error:
            # Only skip the one case that is expected: too few replicates at
            # this timepoint. Any other failure is a bug and must surface.
            if "replicate pairs" not in str(error):
                raise
            skipped.append(int(timepoint))
            continue
        scored[time_column] = timepoint
        results.append(scored)

    if not results:
        raise ValueError(
            "No timepoint could be scored: every one had too few replicate "
            "wells per treatment."
        )
    if skipped:
        print(f"  skipped {len(skipped)} timepoint(s) with too few replicates")
    return pd.concat(results, ignore_index=True)


def leave_one_well_out_score(frame, features, model_factory, seed=0):
    """Balanced accuracy under leave-one-well-out cross-validation.

    Args:
        frame: Well-level rows with Metadata_death_mode and Metadata_Well.
        features: The feature columns to use.
        model_factory: Callable taking a seed and returning an estimator.
        seed: Passed to model_factory.

    Returns:
        The balanced accuracy.

    This exists because measure_floor_noise.py re-typed the scorer rather
    than sharing it, dropped the seed argument that model_factory requires,
    and failed at the first call. A scorer copied between scripts is a
    scorer that drifts between them, which matters more here than the
    duplication: two scripts reporting the same quantity must compute it
    the same way.
    """
    import numpy as np
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import LeaveOneGroupOut

    values = frame[features].to_numpy(float)
    labels = frame["Metadata_death_mode"].to_numpy()
    wells = frame["Metadata_Well"].to_numpy()

    predicted = np.empty_like(labels)
    for train, test in LeaveOneGroupOut().split(values, labels, wells):
        model = model_factory(seed)
        model.fit(values[train], labels[train])
        predicted[test] = model.predict(values[test])
    return float(balanced_accuracy_score(labels, predicted))
