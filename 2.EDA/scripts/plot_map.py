"""Plot the mAP-over-time curves, one line per feature set.

This is the key figure of module 2. The hypothesis predicts that the HCI
curve rises before the SYTOX curve: the HCI stains detect the treatment
response earlier than the live/dead marker does.

Run:
    python 2.EDA/scripts/plot_map.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from utils.config import load_config, repo_root  # noqa: E402

#: Colour per feature set, so every figure in the repo matches.
FEATURE_SET_COLOURS = {
    "hci": "#4c72b0",
    "single_marker": "#c44e52",
    "shape": "#937860",
    "all": "#55a868",
}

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
    results = pd.read_parquet(results_path)

    fig, (overall_axis, treatment_axis) = plt.subplots(1, 2, figsize=(13, 4.6))

    # Left: one line per feature set, averaged over treatments.
    print(f"First timepoint reaching mAP {args.threshold}:")
    for feature_set, group in results.groupby("feature_set"):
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

    overall_axis.axhline(
        args.threshold, color="grey", linestyle=":", linewidth=0.8
    )
    overall_axis.set_xlabel("timepoint")
    overall_axis.set_ylabel("mAP (mean over treatments)")
    overall_axis.set_title("Treatment reproducibility over time, by feature set")
    overall_axis.legend(frameon=False, fontsize=8)

    # Right: HCI minus SYTOX, per treatment. Above zero means HCI wins.
    wide = results.pivot_table(
        index=["Metadata_Time", "Metadata_treatment"],
        columns="feature_set",
        values="mean_average_precision",
    ).reset_index()
    if {"hci", "single_marker"}.issubset(wide.columns):
        wide["advantage"] = wide["hci"] - wide["single_marker"]
        for treatment, group in wide.groupby("Metadata_treatment"):
            group = group.sort_values("Metadata_Time")
            treatment_axis.plot(
                group["Metadata_Time"],
                group["advantage"],
                linewidth=1.0,
                label=treatment,
            )
        treatment_axis.axhline(0, color="black", linewidth=0.8)
    treatment_axis.set_xlabel("timepoint")
    treatment_axis.set_ylabel("mAP(HCI) - mAP(SYTOX)")
    treatment_axis.set_title("HCI advantage per treatment (above 0 = HCI wins)")
    treatment_axis.legend(frameon=False, fontsize=6, ncol=2)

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
    fig.savefig(out_path, dpi=150)
    print(f"\nWrote {out_path.relative_to(repo_root())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
