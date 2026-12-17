"""Plot the mAP-over-time curves, one line per feature set.

This is the key figure of module 2. The hypothesis predicts that the HCI
curve rises before the SYTOX curve: the HCI stains detect the treatment
response earlier than the live/dead marker does.

Run:
    python 2.EDA/scripts/plot_map.py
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

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


from utils.config import load_config, repo_root  # noqa: E402
from utils.plotting import label_time_axis  # noqa: E402
from utils.results import (  # noqa: E402
    describe_path,
    figure_stamp,
    read_results,
    settings_of,
)

#: Colour per feature set, so every figure in the repo matches.
FEATURE_SET_COLOURS = {
    "hci": "#4c72b0",
    "single_marker": "#c44e52",
    "shape": "#937860",
    "all": "#55a868",
}

#: The negative control, shown as a floor rather than averaged in.
CONTROL_TREATMENT = "DMSO"

#: Readable names for the figure.
FEATURE_SET_LABELS = {
    "hci": "HCI (ChromaLIVE + NucleoLive)",
    "single_marker": "SYTOX Green",
    "shape": "shape only",
    "all": "all features",
}

def first_crossing(curve: pd.DataFrame, threshold: float) -> int | None:
    """Return the first timepoint where the curve reaches a threshold.

    Args:
        curve: Rows with Metadata_Time and mean_average_precision, sorted.
        threshold: mAP value to reach.

    Returns:
        The timepoint, or None when the curve never reaches it.
    """
    reached = curve.loc[curve["mean_average_precision"] >= threshold]
    return None if reached.empty else int(reached["Metadata_Time"].iloc[0])

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="mAP value used to report when each feature set first detects.",
    )
    return parser.parse_args(argv)

def main(argv: list[str] | None = None) -> int:
    """Draw the mAP-over-time figure."""
    args = parse_args(argv)
    config = load_config()

    results_path = repo_root() / "2.EDA" / "results" / "map_over_time.parquet"
    if not results_path.is_file():
        raise FileNotFoundError(
            f"{results_path} not found. Run 2.EDA/scripts/run_map.py first."
        )
    results = read_results(results_path, config.window)

    fig, (overall_axis, treatment_axis) = plt.subplots(1, 2, figsize=(13, 4.6))

    # DMSO is the negative control. Its wells share no drug signature, so its
    # mAP is the floor that a real detection must rise above. Averaging it in
    # with the treated conditions would hide exactly that contrast.
    treated = results.loc[results["Metadata_treatment"] != CONTROL_TREATMENT]
    control = results.loc[results["Metadata_treatment"] == CONTROL_TREATMENT]

    print(f"First timepoint reaching mAP {args.threshold} (treated only):")
    for feature_set, group in treated.groupby("feature_set"):
        curve = (
            group.groupby("Metadata_Time")["mean_average_precision"]
            .mean()
            .reset_index()
            .sort_values("Metadata_Time")
        )
        overall_axis.plot(
            curve["Metadata_Time"],
            curve["mean_average_precision"],
            color=FEATURE_SET_COLOURS.get(feature_set, "grey"),
            label=FEATURE_SET_LABELS.get(feature_set, feature_set),
            linewidth=1.8,
        )
        crossing = first_crossing(curve, args.threshold)
        print(
            f"  {FEATURE_SET_LABELS.get(feature_set, feature_set):<32}"
            f"{crossing if crossing is not None else 'never'}"
        )

    # The control floor, drawn from the same feature sets.
    if not control.empty:
        floor = (
            control.groupby("Metadata_Time")["mean_average_precision"]
            .mean()
            .reset_index()
            .sort_values("Metadata_Time")
        )
        overall_axis.plot(
            floor["Metadata_Time"],
            floor["mean_average_precision"],
            color="black",
            linestyle="--",
            linewidth=1.2,
            label=f"{CONTROL_TREATMENT} (negative control floor)",
        )
        print(f"\n{CONTROL_TREATMENT} mean mAP: {floor['mean_average_precision'].mean():.3f}")

    overall_axis.axhline(
        args.threshold, color="grey", linestyle=":", linewidth=0.8
    )
    label_time_axis(overall_axis, config)
    overall_axis.set_ylabel("mAP (mean over treated conditions)")
    overall_axis.set_title("Treatment reproducibility over time, by feature set")
    overall_axis.legend(frameon=False, fontsize=8)

    # Right: HCI minus SYTOX. One line per treatment is unreadable at 13
    # treatments, so show the mean with its spread instead.
    wide = results.pivot_table(
        index=["Metadata_Time", "Metadata_treatment"],
        columns="feature_set",
        values="mean_average_precision",
    ).reset_index()
    if {"hci", "single_marker"}.issubset(wide.columns):
        wide["advantage"] = wide["hci"] - wide["single_marker"]
        treated_advantage = wide.loc[wide["Metadata_treatment"] != CONTROL_TREATMENT]
        summary = (
            treated_advantage.groupby("Metadata_Time")["advantage"]
            .agg(["mean", "std", "count"])
            .reset_index()
            .sort_values("Metadata_Time")
        )
        # Standard error of the mean across treatments.
        summary["sem"] = summary["std"] / summary["count"] ** 0.5
        treatment_axis.fill_between(
            summary["Metadata_Time"],
            summary["mean"] - summary["sem"],
            summary["mean"] + summary["sem"],
            color=FEATURE_SET_COLOURS["hci"],
            alpha=0.25,
            linewidth=0,
        )
        treatment_axis.plot(
            summary["Metadata_Time"],
            summary["mean"],
            color=FEATURE_SET_COLOURS["hci"],
            linewidth=1.8,
            label="mean over treated conditions (+/- SEM)",
        )
        treatment_axis.axhline(0, color="black", linewidth=0.8)
        treatment_axis.legend(frameon=False, fontsize=8)
        share_above = float((summary["mean"] > 0).mean())
        print(
            f"HCI beats SYTOX at {share_above:.0%} of scored timepoints "
            f"(mean advantage {summary['mean'].mean():+.3f})"
        )
    label_time_axis(treatment_axis, config)
    treatment_axis.set_ylabel("mAP(HCI) - mAP(SYTOX)")
    treatment_axis.set_title("HCI advantage (above 0 = HCI wins)")

    for axis in (overall_axis, treatment_axis):
        data_end = int(results["Metadata_Time"].max())
        window = config.window
        if window.end_timepoint < data_end:
            axis.axvspan(window.end_timepoint, data_end, color="grey", alpha=0.15)

    fig.suptitle(f"Module 2 mAP - window: {config.window.label()}")
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    figures_dir = repo_root() / "2.EDA" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    out_path = figures_dir / "map_over_time.png"
    fig.savefig(
        out_path,
        dpi=150,
        metadata=figure_stamp(
            config.window, "map_over_time.parquet", settings_of(results)
        ),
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
