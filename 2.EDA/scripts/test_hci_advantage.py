"""Test whether HCI detects the treatment response before SYTOX does.

The mAP figure suggests the HCI advantage is concentrated early and fades
once SYTOX catches up. This script tests that rather than reading it off a
plot.

The test is PAIRED by treatment: for each treated condition, HCI and SYTOX
score the same wells at the same timepoint, so the pair removes the fact
that some treatments are simply easier to detect than others. The test is
one-sided, because the hypothesis names a direction.

A caution that belongs with the result: a treatment's replicate wells sit
next to each other on the plate, so "replicates resemble each other" and
"neighbouring wells resemble each other" cannot be separated by this design.
That inflates every absolute mAP. It does NOT explain an HCI-over-SYTOX
difference, because both feature sets see the same wells and the same layout.

Run:
    python 2.EDA/scripts/test_hci_advantage.py --split-timepoint 100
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

import pandas as pd
from scipy import stats


from utils.config import load_config, repo_root  # noqa: E402
from utils.results import (  # noqa: E402
    describe_path,
    read_results,
    resolve_output,
    write_results,
)

CONTROL_TREATMENT = "DMSO"

def paired_advantage_test(advantage: pd.Series) -> dict[str, float]:
    """Test whether a paired advantage is greater than zero.

    Args:
        advantage: mAP(HCI) minus mAP(SYTOX), one value per pair.

    Returns:
        The number of pairs, the mean and median advantage, the share of
        pairs that favour HCI, and the one-sided Wilcoxon p value.
    """
    clean = advantage.dropna()
    result: dict[str, float] = {
        "n_pairs": float(len(clean)),
        "mean_advantage": float(clean.mean()),
        "median_advantage": float(clean.median()),
        "share_favouring_hci": float((clean > 0).mean()),
        "p_value": float("nan"),
    }
    # Wilcoxon needs at least a few non-zero differences to be meaningful.
    if len(clean) >= 6 and (clean != 0).any():
        result["p_value"] = float(
            stats.wilcoxon(clean, alternative="greater").pvalue
        )
    return result

def report(
    name: str,
    stats_dict: dict[str, float],
    collected: list[dict] | None = None,
) -> None:
    """Print one test result, and keep it when a list is given.

    Args:
        name: What was compared.
        stats_dict: The paired-test output.
        collected: Appended to, so the numbers this script prints can also
            be written to a stamped file. They are quoted in two READMEs,
            and until now nothing could check them against their source.
    """
    if collected is not None:
        collected.append({"comparison": name, **stats_dict})
    print(
        f"  {name:<22}"
        f"n={stats_dict['n_pairs']:>5.0f}  "
        f"mean={stats_dict['mean_advantage']:+.3f}  "
        f"median={stats_dict['median_advantage']:+.3f}  "
        f"HCI wins {stats_dict['share_favouring_hci']:.0%}  "
        f"p={stats_dict['p_value']:.2g}"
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
        "--split-timepoint",
        type=int,
        default=100,
        help=(
            "Timepoint dividing early from late. The figure shows the HCI "
            "advantage fading near here."
        ),
    )
    return parser.parse_args(argv)

def main(argv: list[str] | None = None) -> int:
    """Run the paired tests and print them."""
    args = parse_args(argv)

    results_path = repo_root() / "2.EDA" / "results" / "map_over_time.parquet"
    if not results_path.is_file():
        raise FileNotFoundError(
            f"{results_path} not found. Run 2.EDA/scripts/run_map.py first."
        )
    config = load_config()
    results = read_results(results_path, config.window)

    wide = results.pivot_table(
        index=["Metadata_Time", "Metadata_treatment"],
        columns="feature_set",
        values="mean_average_precision",
    ).reset_index()
    missing = {"hci", "single_marker"} - set(wide.columns)
    if missing:
        raise ValueError(
            f"Feature set(s) {sorted(missing)} are not in the results. "
            "Re-run run_map.py with both hci and single_marker."
        )

    wide["advantage"] = wide["hci"] - wide["single_marker"]
    treated = wide.loc[wide["Metadata_treatment"] != CONTROL_TREATMENT].copy()

    print("Paired test: mAP(HCI) - mAP(SYTOX), one-sided Wilcoxon")
    print(f"Treated conditions only; split at timepoint {args.split_timepoint}\n")

    print("Every treatment x timepoint pair")
    rows: list[dict] = []
    report("all timepoints", paired_advantage_test(treated["advantage"]), rows)
    early = treated.loc[treated["Metadata_Time"] < args.split_timepoint]
    late = treated.loc[treated["Metadata_Time"] >= args.split_timepoint]
    report(
        f"early (<{args.split_timepoint})",
        paired_advantage_test(early["advantage"]),
        rows,
    )
    report(
        f"late (>={args.split_timepoint})",
        paired_advantage_test(late["advantage"]),
        rows,
    )

    # Per treatment, averaged over the early window. This unit is the more
    # honest one: timepoints within a treatment are not independent.
    print("\nPer treatment, averaged over the early window")
    per_treatment = (
        early.groupby("Metadata_treatment")["advantage"].mean().sort_values()
    )
    for treatment, value in per_treatment.items():
        print(f"  {treatment:<22}{value:+.3f}")
    report("per-treatment means", paired_advantage_test(per_treatment), rows)

    print(
        "\nCaution: replicate wells of a treatment are adjacent on the plate, "
        "so absolute mAP is inflated by plate position. The HCI-vs-SYTOX "
        "difference is unaffected: both see the same wells."
    )
    out_path = resolve_output(
        args.output,
        Path(__file__).resolve().parents[1] / "results" / "hci_advantage.parquet",
    )
    write_results(
        pd.DataFrame(rows),
        out_path,
        config.window,
        settings={
            "split_timepoint": args.split_timepoint,
            "profile": args.profile if hasattr(args, "profile") else "normalized",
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
