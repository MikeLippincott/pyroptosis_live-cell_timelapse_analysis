"""Measure photobleaching and phototoxicity, then set the analysis window.

Three things make a control well drift over a 20 hour timelapse:

  photobleaching  the dye emits less light because the imaging destroyed it.
                  A technical artifact. It lowers intensity.
  phototoxicity   the imaging light damaged the cells, so they change or die
                  without any drug. It can RAISE SYTOX, which looks exactly
                  like a treatment effect and is the worse of the two.
  real biology    the treatment changed the cells. The signal we want.

Only the DMSO control wells can separate the first two from the third,
because they received no drug. This script measures both in DMSO, then
writes config/analysis_window.yaml, which every later module reads.

Run:
    python 1.assess_photobleaching_and_clean/scripts/assess_photobleaching.py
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
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd

# Make the repository root importable when run as a script.

from utils.results import describe_path, resolve_output, write_json_results  # noqa: E402
from utils.config import load_config, repo_root, write_analysis_window  # noqa: E402
from utils.data_loading import (  # noqa: E402
    ALL_CHANNELS,
    feature_columns,
    list_columns,
    load_profiles,
)
from utils.labels import CONTROL, add_treatment_columns  # noqa: E402

#: Feature families whose value depends directly on how bright the image is.
INTENSITY_FAMILIES = ("Intensity_MeanIntensity", "Intensity_IntegratedIntensity")

#: Phototoxicity readouts, measured in the control wells.
PHOTOTOXICITY_FEATURES = {
    "cell_count": "Metadata_single_cell_count",
}


@dataclass
class ChannelDecay:
    """How much a channel's mean intensity changed across the timelapse.

    The profiles are standardized (z-scored), so the change is reported in
    standard-deviation units, not as a percent. A percent change is
    meaningless here: the control baseline sits near zero, so dividing by it
    produces huge numbers that say nothing about bleaching.

    Attributes:
        channel: Channel name.
        n_features: How many intensity features went into the summary.
        first_value: Median intensity over the first timepoints, in SD units.
        last_value: Median intensity over the last timepoints, in SD units.
        change_in_sd: last_value minus first_value, in SD units. Negative
            means the signal fell, which is what photobleaching looks like.
        slope_per_timepoint: Slope of a straight-line fit, in SD units per
            timepoint.
        r_squared: Fit quality of that straight line. A high value means the
            drift is steady rather than noise.
        drift_onset_timepoint: First timepoint where the control trace leaves
            its own early baseline, or None when it never does.
    """

    channel: str
    n_features: int
    first_value: float
    last_value: float
    change_in_sd: float
    slope_per_timepoint: float
    r_squared: float
    drift_onset_timepoint: int | None = None

def intensity_features_for_channel(features: list[str], channel: str) -> list[str]:
    """Return the intensity features measured in one channel.

    Args:
        features: All feature column names.
        channel: Channel name, for example "CL488".

    Returns:
        Feature names that are both an intensity measure and in this channel.
    """
    return [
        f
        for f in features
        if channel in f and any(family in f for family in INTENSITY_FAMILIES)
    ]

def fit_linear_trend(
    timepoints: np.ndarray, values: np.ndarray
) -> tuple[float, float]:
    """Fit value = a + b * t and return the slope and R squared.

    A straight line is the right model here because the profiles are
    standardized: they take negative values, so an exponential or log-linear
    decay model cannot be fitted to them. A negative slope means the signal
    fell over the timelapse.

    Args:
        timepoints: Timepoint numbers.
        values: Signal at each timepoint, in standard-deviation units.

    Returns:
        The slope per timepoint and the R squared of the fit. Both are nan
        when there are too few finite points to fit.
    """
    finite = np.isfinite(values) & np.isfinite(timepoints)
    if finite.sum() < 3:
        return float("nan"), float("nan")

    t = timepoints[finite].astype(float)
    y = values[finite].astype(float)
    slope, intercept = np.polyfit(t, y, 1)

    predicted = slope * t + intercept
    residual_ss = float(np.sum((y - predicted) ** 2))
    total_ss = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1.0 - residual_ss / total_ss if total_ss > 0 else float("nan")
    return float(slope), r_squared

def find_drift_onset(
    timepoints: np.ndarray,
    values: np.ndarray,
    baseline_timepoints: int = 20,
    n_sd: float = 5.0,
    consecutive: int = 5,
) -> int | None:
    """Find the first timepoint where a control trace leaves its own baseline.

    A control well receives no drug, so any sustained departure from its early
    baseline is technical: photobleaching, phototoxicity, or the cells growing
    denser. The timepoint where that departure starts is the point past which
    control and treated wells can no longer be told apart safely.

    The departure must hold for several timepoints in a row, so one noisy
    frame cannot set a false onset.

    Args:
        timepoints: Timepoint numbers, sorted ascending.
        values: Control signal at each timepoint, in SD units.
        baseline_timepoints: How many early timepoints define the baseline.
        n_sd: How many baseline standard deviations count as a departure.
        consecutive: How many timepoints in a row must exceed the threshold.

    Returns:
        The first timepoint of the departure, or None when the trace stays
        inside its baseline for the whole timelapse.
    """
    if len(values) <= baseline_timepoints + consecutive:
        return None

    baseline = values[:baseline_timepoints]
    baseline_mean = float(np.nanmean(baseline))
    baseline_sd = float(np.nanstd(baseline))
    if not np.isfinite(baseline_sd) or baseline_sd == 0:
        return None

    exceeds = np.abs(values - baseline_mean) > n_sd * baseline_sd

    run = 0
    for index in range(baseline_timepoints, len(values)):
        run = run + 1 if exceeds[index] else 0
        if run >= consecutive:
            return int(timepoints[index - consecutive + 1])
    return None

def summarize_channel_decay(
    control: pd.DataFrame,
    features: list[str],
    channel: str,
    edge_timepoints: int = 5,
) -> ChannelDecay | None:
    """Summarize one channel's intensity trend in the control wells.

    Args:
        control: Control-well rows, with a Metadata_Time column.
        features: All feature column names.
        channel: Channel to summarize.
        edge_timepoints: How many timepoints to average at each end, so the
            first and last values are not single noisy frames.

    Returns:
        A ChannelDecay, or None when the channel has no intensity features.
    """
    channel_features = intensity_features_for_channel(features, channel)
    if not channel_features:
        return None

    # One trace per timepoint: the mean across this channel's intensity
    # features, then the median across control wells and FOVs.
    per_row = control[channel_features].mean(axis=1)
    trace = (
        pd.DataFrame(
            {"Metadata_Time": control["Metadata_Time"].to_numpy(), "value": per_row}
        )
        .groupby("Metadata_Time")["value"]
        .median()
        .sort_index()
    )

    timepoints = trace.index.to_numpy()
    values = trace.to_numpy(dtype=float)
    edge = min(edge_timepoints, max(1, len(values) // 4))
    first_value = float(np.nanmedian(values[:edge]))
    last_value = float(np.nanmedian(values[-edge:]))

    slope, r_squared = fit_linear_trend(timepoints, values)
    drift_onset = find_drift_onset(timepoints, values)

    return ChannelDecay(
        channel=channel,
        n_features=len(channel_features),
        first_value=first_value,
        last_value=last_value,
        change_in_sd=last_value - first_value,
        slope_per_timepoint=slope,
        r_squared=r_squared,
        drift_onset_timepoint=drift_onset,
    )

def summarize_phototoxicity(control: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Summarize phototoxicity readouts in the control wells.

    Phototoxicity shows up as cells dying or changing in wells that got no
    drug. Cell count falling is the clearest sign.

    Args:
        control: Control-well rows.

    Returns:
        A mapping of readout name to its first value, last value and
        percent change.
    """
    out: dict[str, dict[str, float]] = {}
    for readout, column in PHOTOTOXICITY_FEATURES.items():
        if column not in control.columns:
            continue
        trace = (
            control.groupby("Metadata_Time")[column].median().sort_index().astype(float)
        )
        edge = min(5, max(1, len(trace) // 4))
        first_value = float(np.nanmedian(trace.to_numpy()[:edge]))
        last_value = float(np.nanmedian(trace.to_numpy()[-edge:]))
        out[readout] = {
            "first_value": first_value,
            "last_value": last_value,
            "percent_change": (
                100.0 * (last_value - first_value) / abs(first_value)
                if first_value != 0
                else float("nan")
            ),
        }
    return out

def recommend_window(
    n_timepoints: int,
    decays: list[ChannelDecay],
    phototoxicity: dict[str, dict[str, float]],
    max_drift_in_sd: float,
    max_cell_count_loss_percent: float,
) -> tuple[int, int, str]:
    """Recommend an analysis window from the control-well measurements.

    This first pass is deliberately conservative: it reports a problem rather
    than guessing where to cut, because cutting timepoints throws away the
    late response that this project is about. A human sets the cut point.

    Any large drift in a control well is a concern, in either direction.
    A fall suggests photobleaching. A rise in SYTOX suggests phototoxic death,
    because untreated cells should not be taking up a dead-cell stain.

    Args:
        n_timepoints: How many timepoints the data has.
        decays: Per-channel intensity summaries, in SD units.
        phototoxicity: Phototoxicity readouts.
        max_drift_in_sd: Control drift above which a channel is a concern,
            in standard-deviation units.
        max_cell_count_loss_percent: Control cell-count loss above which
            phototoxicity is a concern.

    Returns:
        The start timepoint, the end timepoint, and the reason.
    """
    concerns: list[str] = []
    for decay in decays:
        if abs(decay.change_in_sd) >= max_drift_in_sd:
            direction = "fell" if decay.change_in_sd < 0 else "rose"
            concerns.append(
                f"{decay.channel} control intensity {direction} "
                f"{abs(decay.change_in_sd):.2f} SD"
            )

    cell_count = phototoxicity.get("cell_count")
    if cell_count and cell_count["percent_change"] <= -max_cell_count_loss_percent:
        concerns.append(
            f"control cell count fell {abs(cell_count['percent_change']):.0f}%"
        )

    if not concerns:
        return (
            1,
            n_timepoints,
            "No control-well readout exceeded its threshold, so the full "
            "timelapse is kept.",
        )

    # The control wells received no drug, so the earliest timepoint at which
    # one of them leaves its own baseline is where technical drift starts to
    # compete with the treatment response. Ending the window just before it
    # keeps the part of the timelapse where a difference means biology.
    onsets = {
        decay.channel: decay.drift_onset_timepoint
        for decay in decays
        if decay.drift_onset_timepoint is not None
    }
    if not onsets:
        return (
            1,
            n_timepoints,
            "Control drift found but no onset timepoint: "
            + "; ".join(concerns)
            + ". Set the window by hand in config/analysis_window.yaml "
            "(see ANALYSIS_PLAN.md, Q1.3).",
        )

    earliest_channel = min(onsets, key=lambda channel: onsets[channel])
    earliest = onsets[earliest_channel]
    onset_text = ", ".join(f"{channel} at {tp}" for channel, tp in sorted(onsets.items()))

    return (
        1,
        max(1, earliest - 1),
        f"Control wells drift without any drug ({'; '.join(concerns)}). "
        f"The earliest control drift is {earliest_channel} at timepoint "
        f"{earliest} (all onsets: {onset_text}), so the window ends just "
        "before it. Past that point a control well and a treated well cannot "
        "be told apart safely. This is a PROPOSED cut: review the figure and "
        "set the final range by hand in config/analysis_window.yaml "
        "(see ANALYSIS_PLAN.md, Q1.3 and Q1.5)."
    )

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
            "Which profile file to read. Default is normalized, because "
            "feature selection can remove the raw intensity features that "
            "photobleaching is measured on."
        ),
    )
    parser.add_argument(
        "--max-drift-in-sd",
        type=float,
        default=0.5,
        help=(
            "Control intensity drift above which a channel is flagged, in "
            "standard-deviation units. The profiles are standardized, so "
            "drift is measured in SD, not as a percent."
        ),
    )
    parser.add_argument(
        "--max-cell-count-loss-percent",
        type=float,
        default=20.0,
        help="Control cell-count loss above which phototoxicity is flagged.",
    )
    parser.add_argument(
        "--write-window",
        action="store_true",
        help=(
            "Write config/analysis_window.yaml. Without this flag the script "
            "only reports, so it cannot change other modules by accident."
        ),
    )
    return parser.parse_args(argv)

def main(argv: list[str] | None = None) -> int:
    """Run the assessment and optionally write the analysis window."""
    args = parse_args(argv)
    config = load_config()

    print(f"Profile:        {args.profile}")
    print(f"Current window: {config.window.label()}")

    all_columns = list_columns(config, args.profile)
    features = feature_columns(all_columns)

    # Read only what is needed: the intensity features and the phototoxicity
    # readouts. The full file is 2171 features wide.
    wanted_features = sorted(
        {
            feature
            for channel in ALL_CHANNELS
            for feature in intensity_features_for_channel(features, channel)
        }
    )
    metadata_wanted = [
        column
        for column in (
            *PHOTOTOXICITY_FEATURES.values(),
            "Metadata_Inducer1",
            "Metadata_Inducer1_dose",
            "Metadata_Inducer2",
            "Metadata_Inducer2_dose",
            "Metadata_Inhibitor",
            "Metadata_Inhibitor_dose",
        )
        if column in all_columns
    ]

    # apply_window=False: this script decides the window, so it must see
    # every timepoint, including any the current window excludes.
    frame = load_profiles(
        config,
        profile=args.profile,
        columns=wanted_features + metadata_wanted,
        apply_window=False,
    )
    frame = add_treatment_columns(frame)

    n_timepoints = int(frame["Metadata_Time"].max())
    control = frame.loc[frame["Metadata_death_mode"] == CONTROL]
    control_wells = sorted(control["Metadata_Well"].unique())
    print(f"Timepoints:     {n_timepoints}")
    print(f"Control wells:  {', '.join(control_wells)}")

    if control.empty:
        raise ValueError(
            "No control wells found. Photobleaching cannot be separated from "
            "biology without an untreated well."
        )

    decays = [
        decay
        for channel in ALL_CHANNELS
        if (decay := summarize_channel_decay(control, features, channel)) is not None
    ]
    phototoxicity = summarize_phototoxicity(control)

    print("\nPhotobleaching / drift (control wells, intensity features)")
    print("Values are in standard-deviation units: the profiles are standardized.")
    print(
        f"{'channel':<12}{'n_feat':>7}{'first SD':>10}{'last SD':>10}"
        f"{'change SD':>11}{'slope/tp':>11}{'R2':>7}{'drift at':>10}"
    )
    for decay in decays:
        onset = (
            str(decay.drift_onset_timepoint)
            if decay.drift_onset_timepoint is not None
            else "none"
        )
        print(
            f"{decay.channel:<12}{decay.n_features:>7}{decay.first_value:>10.3f}"
            f"{decay.last_value:>10.3f}{decay.change_in_sd:>11.3f}"
            f"{decay.slope_per_timepoint:>11.5f}{decay.r_squared:>7.2f}"
            f"{onset:>10}"
        )

    print("\nPhototoxicity (control wells)")
    for readout, stats in phototoxicity.items():
        print(
            f"{readout:<12} {stats['first_value']:>10.1f} -> "
            f"{stats['last_value']:>10.1f}  ({stats['percent_change']:+.1f}%)"
        )

    start, end, reason = recommend_window(
        n_timepoints,
        decays,
        phototoxicity,
        args.max_drift_in_sd,
        args.max_cell_count_loss_percent,
    )
    print(f"\nRecommended window: timepoints {start}-{end}")
    print(f"Reason: {reason}")

    results_dir = repo_root() / "1.assess_photobleaching_and_clean" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    results_path = resolve_output(
        args.output, results_dir / "photobleaching_summary.json"
    )
    # Stamped like every parquet here. This file records a RECOMMENDED
    # window, which is not the same as the window it ran under: the
    # recommendation is its output, and the stamp says what it saw. This
    # script reads the whole timelapse on purpose, so the two differ by
    # design and the stamp is what makes that legible.
    write_json_results(
        {
            "profile": args.profile,
            "n_timepoints": n_timepoints,
            "control_wells": control_wells,
            "photobleaching": [asdict(decay) for decay in decays],
            "phototoxicity": phototoxicity,
            "recommended_window": {"start": start, "end": end, "reason": reason},
        },
        results_path,
        config.window,
        settings={"profile": args.profile, "reads_whole_timelapse": True},
    )
    print(f"\nWrote {describe_path(results_path)}")

    if args.write_window:
        path = write_analysis_window(
            start_timepoint=start,
            end_timepoint=end,
            source="1.assess_photobleaching_and_clean",
            reason=reason,
            extra={
                "change_in_sd_by_channel": {
                    decay.channel: round(decay.change_in_sd, 3) for decay in decays
                },
                "phototoxicity": {
                    readout: round(stats["percent_change"], 2)
                    for readout, stats in phototoxicity.items()
                },
            },
        )
        print(f"Wrote {describe_path(path)} - every module now uses it.")
    else:
        print("Window not written. Re-run with --write-window to apply it.")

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
