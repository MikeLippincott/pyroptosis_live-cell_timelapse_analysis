"""Plot the death-mode results: accuracy per feature set, and the calls.

The right-hand panels are the result the module exists for. A model trained
only on DMSO, nigericin + LPS and staurosporine says what the held-out
compounds look like. HCI and SYTOX are shown side by side because they
disagree, and the disagreement is the finding.

Run:
    python 4.predicting_cell_death_mode/scripts/plot_death_mode.py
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

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


from utils.results import describe_path, figure_stamp, read_json_results  # noqa: E402
from utils.config import load_config, repo_root  # noqa: E402

FEATURE_SET_LABELS = {
    "hci": "HCI",
    "single_marker": "SYTOX",
    "hci_and_single_marker": "HCI + SYTOX",
    "shape": "shape only",
}

FEATURE_SET_COLOURS = {
    "hci": "#4c72b0",
    "single_marker": "#c44e52",
    "hci_and_single_marker": "#55a868",
    "shape": "#937860",
}

def main() -> int:
    """Draw the module 4 figure."""
    config = load_config()
    results_path = (
        repo_root() / "4.predicting_cell_death_mode" / "results" /
        "death_mode_results.json"
    )
    if not results_path.is_file():
        raise FileNotFoundError(
            f"{results_path} not found. Run train_death_mode.py first."
        )
    results = read_json_results(results_path, config.window)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    accuracy_axis, hci_axis, sytox_axis = axes

    # Left: balanced accuracy per feature set.
    ordered = sorted(
        results.items(), key=lambda item: item[1]["balanced_accuracy"]
    )
    names = [FEATURE_SET_LABELS.get(name, name) for name, _ in ordered]
    values = [entry["balanced_accuracy"] for _, entry in ordered]
    colours = [FEATURE_SET_COLOURS.get(name, "grey") for name, _ in ordered]
    accuracy_axis.barh(names, values, color=colours)
    chance = list(results.values())[0]["chance"]
    accuracy_axis.axvline(
        chance, color="black", linestyle="--", linewidth=1,
        label=f"chance ({chance:.2f})",
    )

    # The shuffled-label null is the bar each result must clear. Chance alone
    # is not enough: a small, grouped dataset can beat chance by luck.
    nulls = [entry.get("null_well_mean") for _, entry in ordered]
    if any(value is not None for value in nulls):
        accuracy_axis.barh(
            names,
            [value or 0.0 for value in nulls],
            color="black",
            alpha=0.35,
            height=0.35,
            label="shuffled labels (null)",
        )
    for index, (value, (name, entry)) in enumerate(zip(values, ordered)):
        p_value = entry.get("null_p_value")
        suffix = f", p={p_value:.3g}" if p_value is not None else ""
        accuracy_axis.text(
            value + 0.01,
            index,
            f"{value:.3f} ({entry['n_features']} feat{suffix})",
            va="center",
            fontsize=8,
        )
    accuracy_axis.set_xlim(0, 1.25)
    accuracy_axis.set_xlabel("balanced accuracy per well (leave-one-well-out)")
    accuracy_axis.set_title("Death-mode prediction accuracy")
    accuracy_axis.legend(frameon=False, fontsize=8, loc="lower right")

    # Right: the calls on the held-out compounds, HCI vs SYTOX.
    for axis, feature_set in ((hci_axis, "hci"), (sytox_axis, "single_marker")):
        if feature_set not in results:
            continue
        table = pd.DataFrame(results[feature_set]["held_out_predictions"])
        table = table.reindex(sorted(table.index))
        image = axis.imshow(
            table.to_numpy(), cmap="viridis", vmin=0, vmax=1, aspect="auto"
        )
        axis.set_xticks(range(len(table.columns)))
        axis.set_xticklabels(table.columns, rotation=30, ha="right")
        axis.set_yticks(range(len(table.index)))
        axis.set_yticklabels(table.index, fontsize=8)
        for row in range(len(table.index)):
            for column in range(len(table.columns)):
                value = table.iloc[row, column]
                axis.text(
                    column,
                    row,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    color="white" if value < 0.6 else "black",
                    fontsize=8,
                )
        axis.set_title(
            f"Held-out calls: {FEATURE_SET_LABELS.get(feature_set, feature_set)}"
        )
        fig.colorbar(image, ax=axis, fraction=0.03, label="mean probability")

    fig.suptitle(
        "Module 4: predicting death mode from a model that never saw these "
        f"compounds - window: {config.window.label()}"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    figures_dir = repo_root() / "4.predicting_cell_death_mode" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    out_path = figures_dir / "death_mode_predictions.png"
    fig.savefig(
        out_path,
        dpi=150,
        metadata=figure_stamp(config.window, "death_mode_results.json"),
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
