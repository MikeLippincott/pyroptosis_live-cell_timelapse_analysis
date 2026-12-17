"""Plot control-well intensity and cell count over the timelapse.

The figure is the deliverable of module 1: the numbers alone cannot show
whether a drift is a steady decay (photobleaching) or a late turn
(phototoxic death). A treated well is drawn alongside each control trace, so
a reader can see how large the technical drift is next to a real response.

Run:
    python 1.assess_photobleaching_and_clean/scripts/plot_photobleaching.py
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

matplotlib.use("Agg")  # No display on a headless machine.

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


from utils.results import describe_path, figure_stamp  # noqa: E402
from utils.config import load_config, repo_root  # noqa: E402
from utils.plotting import label_time_axis  # noqa: E402
from utils.data_loading import (  # noqa: E402
    ALL_CHANNELS,
    feature_columns,
    list_columns,
    load_profiles,
)
from utils.labels import add_treatment_columns  # noqa: E402

from assess_photobleaching import (  # noqa: E402
    PHOTOTOXICITY_FEATURES,
    intensity_features_for_channel,
)

#: Treatments drawn for comparison, as treatment name -> colour.
COMPARISON_TREATMENTS = {
    "DMSO": "#4c72b0",
    "Nigericin_5+LPS_1": "#c44e52",
    "Staurosporin_1": "#dd8452",
}

def channel_trace(
    frame: pd.DataFrame, features: list[str], channel: str
) -> pd.DataFrame:
    """Return one median intensity trace per treatment for a channel.

    Args:
        frame: Profiles with Metadata_Time and Metadata_treatment.
        features: All feature column names.
        channel: Channel to trace.

    Returns:
        A dataframe indexed by timepoint with one column per treatment.
    """
    channel_features = intensity_features_for_channel(features, channel)
    if not channel_features:
        return pd.DataFrame()

    working = frame.loc[frame["Metadata_treatment"].isin(COMPARISON_TREATMENTS)].copy()
    working["value"] = working[channel_features].mean(axis=1)
    return (
        working.groupby(["Metadata_Time", "Metadata_treatment"])["value"]
        .median()
        .unstack("Metadata_treatment")
        .sort_index()
    )

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        default="normalized",
        choices=["normalized", "feature_selected"],
        help="Which profile file to read.",
    )
    return parser.parse_args(argv)

def main(argv: list[str] | None = None) -> int:
    """Draw the module 1 figure."""
    args = parse_args(argv)
    config = load_config()

    all_columns = list_columns(config, args.profile)
    features = feature_columns(all_columns)
    wanted = sorted(
        {
            feature
            for channel in ALL_CHANNELS
            for feature in intensity_features_for_channel(features, channel)
        }
    )
    metadata_wanted = [
        column
        for column in (*PHOTOTOXICITY_FEATURES.values(), *(
            "Metadata_Inducer1",
            "Metadata_Inducer1_dose",
            "Metadata_Inducer2",
            "Metadata_Inducer2_dose",
            "Metadata_Inhibitor",
            "Metadata_Inhibitor_dose",
        ))
        if column in all_columns
    ]

    # apply_window=False: the figure should show the whole timelapse,
    # including anything the current window excludes, with the window drawn on.
    frame = add_treatment_columns(
        load_profiles(
            config,
            profile=args.profile,
            columns=wanted + metadata_wanted,
            apply_window=False,
        )
    )

    window = config.window
    n_panels = len(ALL_CHANNELS) + 1
    fig, axes = plt.subplots(1, n_panels, figsize=(4 * n_panels, 3.6), sharex=True)

    for axis, channel in zip(axes, ALL_CHANNELS):
        trace = channel_trace(frame, features, channel)
        for treatment, colour in COMPARISON_TREATMENTS.items():
            if treatment in trace.columns:
                axis.plot(
                    trace.index,
                    trace[treatment],
                    color=colour,
                    label=treatment,
                    linewidth=1.2,
                )
        axis.axhline(0, color="grey", linewidth=0.6, linestyle=":")
        axis.set_title(channel)
        label_time_axis(axis, config)
        axis.set_ylabel("mean intensity (SD units)")

    # Cell count: the clearest phototoxicity readout.
    count_axis = axes[-1]
    count_column = PHOTOTOXICITY_FEATURES["cell_count"]
    if count_column in frame.columns:
        counts = (
            frame.loc[frame["Metadata_treatment"].isin(COMPARISON_TREATMENTS)]
            .groupby(["Metadata_Time", "Metadata_treatment"])[count_column]
            .median()
            .unstack("Metadata_treatment")
            .sort_index()
        )
        for treatment, colour in COMPARISON_TREATMENTS.items():
            if treatment in counts.columns:
                count_axis.plot(
                    counts.index, counts[treatment], color=colour, linewidth=1.2
                )
    count_axis.set_title("single cell count")
    label_time_axis(count_axis, config)
    count_axis.set_ylabel("cells per FOV")

    for axis in axes:
        # Shade the timepoints the current window excludes.
        if window.start_timepoint > 1:
            axis.axvspan(0, window.start_timepoint, color="grey", alpha=0.15)
        data_end = int(frame["Metadata_Time"].max())
        if window.end_timepoint < data_end:
            axis.axvspan(window.end_timepoint, data_end, color="grey", alpha=0.15)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
    fig.suptitle(
        f"Control vs treated intensity over the timelapse - window: {window.label()}"
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.97))

    figures_dir = repo_root() / "1.assess_photobleaching_and_clean" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    out_path = figures_dir / "control_intensity_over_time.png"
    fig.savefig(
        out_path,
        dpi=150,
        metadata=figure_stamp(config.window, "photobleaching_summary.json"),
    )
    print(f"Wrote {describe_path(out_path)}")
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
