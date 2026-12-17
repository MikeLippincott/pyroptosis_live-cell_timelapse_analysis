"""When does each readout first see a well depart from the controls?

Module 2 showed the HCI advantage as a curve averaged over treatments. This
module measures it PER WELL, as a time: the first timepoint at which a well
stops looking like a control well.

The fairness rule that makes the comparison honest
--------------------------------------------------
The obvious design is to threshold SYTOX intensity and compare it against a
multivariate distance over ~1,300 HCI features. That comparison is rigged:
the HCI side gets 1,300 chances to cross a threshold and the SYTOX side gets
one, so HCI would look earlier even on noise.

Here BOTH readouts get the SAME treatment. Each feature set is reduced to
one number per well per timepoint - the Euclidean distance from the control
centroid in that feature set's own space - and the SAME onset rule is applied
to both. SYTOX is given all 460 of its features, not one.

A well's onset is the first timepoint from which its distance stays above
the control baseline for several timepoints in a row.

Run:
    python 3.compare_sytox_to_CL/scripts/onset_timing.py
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
from scipy import stats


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

#: The control wells, named by TREATMENT. utils.labels.CONTROL is the
#: death-mode LABEL ("control"), which is a different string: confusing the
#: two silently finds no control wells at all.
CONTROL_TREATMENT = "DMSO"

COMPARED_SETS = ("hci", "single_marker")

def _pairwise_distance(
    values: np.ndarray, centroids: np.ndarray, metric: str
) -> np.ndarray:
    """Distance of each row from its own centroid.

    Args:
        values: One row per well, already scaled.
        centroids: The centroid each row is measured against.
        metric: "euclidean" compares how FAR a well has moved.
            "cosine" compares the DIRECTION it moved in and ignores how far.
            Module 2's mAP uses cosine, so running this module with cosine
            tests whether the two modules disagree only because of geometry.

    Returns:
        One distance per row.

    Raises:
        ValueError: When the metric is not known.
    """
    if metric == "euclidean":
        return np.sqrt(np.nanmean((values - centroids) ** 2, axis=1))
    if metric == "cosine":
        # Cosine distance between a well and its centroid, both as vectors
        # from the origin of the scaled feature space.
        dot = np.nansum(values * centroids, axis=1)
        norms = np.sqrt(np.nansum(values**2, axis=1)) * np.sqrt(
            np.nansum(centroids**2, axis=1)
        )
        # A zero-length vector has no direction, so call it maximally far.
        with np.errstate(invalid="ignore", divide="ignore"):
            similarity = np.where(norms > 0, dot / norms, -1.0)
        return 1.0 - similarity
    raise ValueError(
        f"metric must be 'euclidean' or 'cosine', got {metric!r}"
    )

def control_distance_traces(
    well_level: pd.DataFrame,
    features: list[str],
    baseline_timepoints: int,
    metric: str = "euclidean",
) -> pd.DataFrame:
    """Distance of every well from the control centroid, over time.

    The centroid is computed per timepoint from the control wells, so a
    drift shared by every well (photobleaching, crowding) cancels out: it
    moves the controls too. What is left is how far a well has moved AWAY
    from the controls.

    Features are scaled by their spread in the control wells during the
    baseline period, so no single loud feature dominates the distance.

    Args:
        well_level: One row per well per timepoint.
        features: Feature columns defining the space.
        baseline_timepoints: How many early timepoints define the baseline.

    Returns:
        A frame of Metadata_Well, Metadata_Time, Metadata_treatment, distance.
    """
    is_control = well_level["Metadata_treatment"] == CONTROL_TREATMENT
    if not is_control.any():
        raise ValueError(
            "No control wells found, so there is no reference to measure "
            "distance from."
        )

    timepoints = sorted(well_level["Metadata_Time"].unique())
    baseline_times = set(timepoints[:baseline_timepoints])

    # Scale each feature by its spread at baseline, so that every feature
    # contributes comparably instead of by its raw units.
    #
    # The spread is taken over ALL wells, not only the 4 control wells:
    # 4 wells give a very noisy estimate, and a feature that happens to be
    # nearly constant across those 4 would get a tiny divisor and then
    # dominate the distance. Nothing has been treated yet at baseline, so
    # every well is a fair contributor.
    baseline_rows = well_level.loc[
        well_level["Metadata_Time"].isin(baseline_times), features
    ]
    scale = baseline_rows.std(ddof=0).to_numpy()

    # Floor the divisor relative to the typical spread. Without a floor, a
    # feature with a near-zero baseline spread divides by almost nothing and
    # sends the distance to astronomical values.
    finite_scale = scale[np.isfinite(scale) & (scale > 0)]
    floor = 1e-3 * float(np.median(finite_scale)) if finite_scale.size else 1.0
    scale = np.where(np.isfinite(scale) & (scale > floor), scale, floor)

    records: list[dict] = []
    for timepoint, at_time in well_level.groupby("Metadata_Time"):
        is_control_now = (
            at_time["Metadata_treatment"] == CONTROL_TREATMENT
        ).to_numpy()
        if not is_control_now.any():
            continue

        values = at_time[features].to_numpy(dtype=float)
        control_values = values[is_control_now]
        centroid = control_values.mean(axis=0)
        n_controls = len(control_values)

        # A control well must not be measured against a centroid it helped
        # define, or it sits artificially close to it and the threshold built
        # from those distances is far too tight. Each control is compared
        # with the centroid of the OTHER controls instead.
        centroids = np.tile(centroid, (len(values), 1))
        if n_controls > 1:
            held_out = (
                centroid * n_controls - control_values
            ) / (n_controls - 1)
            centroids[is_control_now] = held_out

        scaled_values = values / scale
        scaled_centroids = centroids / scale
        distances = _pairwise_distance(
            scaled_values, scaled_centroids, metric
        )

        records.append(
            pd.DataFrame(
                {
                    "Metadata_Well": at_time["Metadata_Well"].to_numpy(),
                    "Metadata_Time": int(timepoint),
                    "Metadata_treatment": at_time["Metadata_treatment"].to_numpy(),
                    "distance": distances,
                    "is_control": is_control_now,
                }
            )
        )
    return pd.concat(records, ignore_index=True)

def find_onset(
    trace: pd.DataFrame,
    consecutive: int,
) -> int | None:
    """First timepoint from which a well stays outside the control envelope.

    Args:
        trace: One well's rows, sorted by timepoint, carrying distance and
            the envelope for that timepoint.
        consecutive: How many timepoints in a row must exceed it, so one
            noisy frame cannot claim an onset.

    Returns:
        The onset timepoint, or None when the well never departs.
    """
    above = (trace["distance"] > trace["envelope"]).to_numpy()
    times = trace["Metadata_Time"].to_numpy()
    run = 0
    for index, is_above in enumerate(above):
        run = run + 1 if is_above else 0
        if run >= consecutive:
            return int(times[index - consecutive + 1])
    return None

def onsets_for_feature_set(
    well_level: pd.DataFrame,
    features: list[str],
    baseline_timepoints: int,
    n_sd: float,
    consecutive: int,
    metric: str = "euclidean",
    leave_one_out: bool = False,
) -> pd.DataFrame:
    """Compute every well's onset in one feature set's space.

    The threshold is an envelope recomputed AT EACH TIMEPOINT from the
    control wells themselves. A fixed threshold taken from the early
    baseline does not work here: the control wells drift apart as the
    timelapse runs, so they cross such a threshold themselves and every
    well appears to depart. Comparing against the controls at the SAME
    timepoint cancels any drift the whole plate shares.

    Args:
        well_level: One row per well per timepoint.
        features: Feature columns.
        baseline_timepoints: How many early timepoints set the feature scale.
        n_sd: How far above the control spread a well must sit to count as
            departed, in units of the control spread at that timepoint.
        consecutive: How many timepoints in a row must exceed the envelope.

    Returns:
        A frame of Metadata_Well, Metadata_treatment and onset.
    """
    traces = control_distance_traces(
        well_level, features, baseline_timepoints, metric
    )

    # Envelope per timepoint: the control wells' own mean distance plus a
    # margin set by how much they vary among themselves right then.
    controls = traces.loc[traces["is_control"]]
    control_wells = set(controls["Metadata_Well"].unique())

    def envelope_from(pool: pd.DataFrame) -> pd.DataFrame:
        stats = pool.groupby("Metadata_Time")["distance"].agg(["mean", "std"])
        stats["envelope"] = stats["mean"] + n_sd * stats["std"].fillna(0.0)
        return stats[["envelope"]]

    shared = envelope_from(controls)

    records = []
    for well, trace in traces.groupby("Metadata_Well"):
        # A control well judged against an envelope it helps define is
        # partly hiding itself: with four controls it supplies a quarter of
        # the mean, so drifting raises its own threshold. Leaving it out
        # makes the control false-positive count honest. Treated wells are
        # never in the envelope, so this changes nothing for them.
        if leave_one_out and well in control_wells:
            bound = envelope_from(controls[controls["Metadata_Well"] != well])
        else:
            bound = shared
        trace = trace.merge(bound, left_on="Metadata_Time", right_index=True)
        trace = trace.sort_values("Metadata_Time")
        records.append(
            {
                "Metadata_Well": well,
                "Metadata_treatment": trace["Metadata_treatment"].iloc[0],
                "onset": find_onset(trace, consecutive),
            }
        )
    out = pd.DataFrame(records)
    # The shared envelope, reported for context. Under leave-one-out each
    # control is judged against a slightly different bound, so this is the
    # envelope the treated wells saw, which is all of them.
    out.attrs["median_envelope"] = float(shared["envelope"].median())
    return out

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--leave-one-out-envelope",
        action="store_true",
        help=(
            "Exclude each control well from the envelope it is judged "
            "against. A control that drifts otherwise raises its own "
            "threshold and partly hides itself, so the control "
            "false-positive count comes out optimistic. Treated wells are "
            "never in the envelope, so this changes nothing for them."
        ),
    )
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
            "Default is normalized: 465 features per channel evenly, so "
            "neither readout wins on feature count."
        ),
    )
    parser.add_argument(
        "--baseline-timepoints",
        type=int,
        default=20,
        help="How many early timepoints define the control baseline.",
    )
    parser.add_argument(
        "--n-sd",
        type=float,
        default=3.0,
        help=(
            "How far above the control wells' own spread, at the same "
            "timepoint, a well must sit to count as departed."
        ),
    )
    parser.add_argument(
        "--metric",
        default="euclidean",
        choices=["euclidean", "cosine"],
        help=(
            "How distance from the controls is measured. euclidean asks how "
            "FAR a well moved; cosine asks which DIRECTION it moved in. "
            "Module 2's mAP uses cosine, so --metric cosine tests whether "
            "the two modules disagree only because of geometry."
        ),
    )
    parser.add_argument(
        "--consecutive",
        type=int,
        default=5,
        help="Timepoints in a row that must exceed the threshold.",
    )
    return parser.parse_args(argv)

def main(argv: list[str] | None = None) -> int:
    """Compute and compare the onsets."""
    args = parse_args(argv)
    config = load_config()

    print(f"Profile: {args.profile}")
    print(f"Metric:  {args.metric}")
    print(f"Window:  {config.window.label()}")
    print(
        f"Onset rule: distance > the control envelope (control mean + "
        f"{args.n_sd} SD at the SAME timepoint), for {args.consecutive} "
        "timepoints in a row"
    )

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

    sets = feature_sets(config, features)
    onsets: dict[str, pd.DataFrame] = {}
    for name in COMPARED_SETS:
        feature_list = sets[name]
        print(f"\n{name}: {len(feature_list)} features")
        result = onsets_for_feature_set(
            well_level,
            feature_list,
            args.baseline_timepoints,
            args.n_sd,
            args.consecutive,
            args.metric,
            leave_one_out=args.leave_one_out_envelope,
        )
        print(f"  median envelope: {result.attrs['median_envelope']:.3f}")
        n_departed = result["onset"].notna().sum()
        print(f"  wells that departed: {n_departed} of {len(result)}")
        controls = result.loc[result["Metadata_treatment"] == CONTROL_TREATMENT]
        print(
            f"  control wells that departed: "
            f"{controls['onset'].notna().sum()} of {len(controls)} "
            "(should be few)"
        )
        onsets[name] = result

    merged = onsets["hci"].merge(
        onsets["single_marker"],
        on=["Metadata_Well", "Metadata_treatment"],
        suffixes=("_hci", "_sytox"),
    )
    merged["lead"] = merged["onset_sytox"] - merged["onset_hci"]

    print("\nPer well, treated conditions only (lead > 0 means HCI first)")
    print(f"  {'well':<6}{'treatment':<22}{'HCI':>6}{'SYTOX':>7}{'lead':>7}")
    treated = merged.loc[merged["Metadata_treatment"] != CONTROL_TREATMENT].sort_values(
        ["Metadata_treatment", "Metadata_Well"]
    )
    for _, row in treated.iterrows():
        hci = row["onset_hci"]
        sytox = row["onset_sytox"]
        lead = row["lead"]
        print(
            f"  {row['Metadata_Well']:<6}{row['Metadata_treatment']:<22}"
            f"{'-' if pd.isna(hci) else int(hci):>6}"
            f"{'-' if pd.isna(sytox) else int(sytox):>7}"
            f"{'-' if pd.isna(lead) else int(lead):>7}"
        )

    paired = treated.dropna(subset=["lead"])
    print(
        f"\nWells where BOTH readouts departed: {len(paired)} of {len(treated)}"
    )
    if len(paired) >= 6:
        test = stats.wilcoxon(paired["lead"], alternative="greater")
        print(
            f"  median lead {paired['lead'].median():+.0f} timepoints, "
            f"mean {paired['lead'].mean():+.1f}, "
            f"HCI first in {(paired['lead'] > 0).mean():.0%} of wells, "
            f"one-sided Wilcoxon p = {test.pvalue:.3g}"
        )
    else:
        print("  too few paired wells for a test")

    # A well that only ONE readout ever sees is itself informative, and a
    # paired test silently drops it.
    only_hci = treated["onset_hci"].notna() & treated["onset_sytox"].isna()
    only_sytox = treated["onset_sytox"].notna() & treated["onset_hci"].isna()
    print(
        f"  seen only by HCI: {int(only_hci.sum())} well(s); "
        f"only by SYTOX: {int(only_sytox.sum())} well(s)"
    )

    results_dir = repo_root() / "3.compare_sytox_to_CL" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = resolve_output(args.output, results_dir / "onset_timing.parquet")
    write_results(
        merged,
        out_path,
        config.window,
        settings={
            "leave_one_out_envelope": args.leave_one_out_envelope,
            "metric": args.metric,
            "n_sd": args.n_sd,
            "consecutive": args.consecutive,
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
