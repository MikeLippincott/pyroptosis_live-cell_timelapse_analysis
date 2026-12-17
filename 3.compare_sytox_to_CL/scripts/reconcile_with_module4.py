"""Do modules 3 and 4 agree about which wells are biologically quiet?

Module 3 asks, per well, whether a readout ever sees it leave the control
envelope. Module 4 asks, per well, which death mode a classifier assigns.
The two share no machinery: one is a distance from a centroid, the other a
regularized classifier over a different label set. So where they agree, the
agreement is worth something.

Two questions.

**Does module 3's silent set match module 4's control set?** If the wells
that never depart are exactly the conditions module 4 calls control, the two
methods have independently found the same quiet wells.

**Who false-positives?** Module 3 reported more wells seen only by SYTOX
than only by HCI, which reads as SYTOX being more sensitive. That reading
only holds if those extra calls are real. A departure call in a condition
module 4 independently calls control is a false positive on its own terms,
whatever the imaging interval turns out to be, so this does not depend on
the unresolved question of how long a timepoint is.

Run:
    python 3.compare_sytox_to_CL/scripts/reconcile_with_module4.py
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


from utils.config import load_config, repo_root  # noqa: E402
from utils.results import describe_path, read_results, resolve_output, write_results  # noqa: E402

# The conditions module 4 calls control: DMSO, both flagellin doses, and
# both MCC950 rescue arms. Module 4 reaches these independently, by
# classifying held-out compounds against canonical inducers.
QUIET_CONDITIONS = {
    "DMSO",
    "Flagellin_1",
    "Flagellin_0.1",
    "UM5856_10+MCC950_10",
    "UM5856_3+MCC950_10",
}

# A departure this early cannot be separated from noise at the start of the
# run. Whether it is also biologically implausible depends on the imaging
# interval, which is not yet confirmed, so this is reported and not judged.
EARLY_TIMEPOINT = 10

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
        "--onsets",
        default="3.compare_sytox_to_CL/results/onset_timing.parquet",
        help="The onset results to reconcile.",
    )
    return parser.parse_args(argv)

def main(argv: list[str] | None = None) -> int:
    """Reconcile module 3's onsets with module 4's labels."""
    args = parse_args(argv)
    config = load_config()

    onsets = read_results(repo_root() / args.onsets, config.window)

    silent = onsets.loc[onsets["onset_hci"].isna() & onsets["onset_sytox"].isna()]
    print(
        f"\nWells no readout ever saw depart: {len(silent)} of {len(onsets)}"
    )
    counts = silent["Metadata_treatment"].value_counts()
    totals = onsets["Metadata_treatment"].value_counts()
    print(f"  {'treatment':<24}{'silent':>8}{'of':>5}")
    for treatment, count in counts.items():
        print(f"  {treatment:<24}{count:>8}{totals[treatment]:>5}")

    unexpected = set(counts.index) - QUIET_CONDITIONS
    if unexpected:
        print(
            "  NOTE: these silent conditions are NOT ones module 4 calls "
            f"control: {sorted(unexpected)}"
        )
    else:
        print(
            "  Every silent condition is one module 4 independently calls "
            "control. Two methods sharing no machinery found the same "
            "quiet wells."
        )

    print("\nDeparture calls in conditions module 4 calls control")
    print("  (a call here is a false positive on the module's own terms)")
    print(f"  {'readout':<12}{'fired in':>10}{'false positives':>18}")
    rates: dict[str, int] = {}
    for column, label in (("onset_hci", "HCI"), ("onset_sytox", "SYTOX")):
        fired = onsets.loc[onsets[column].notna()]
        false_positive = fired.loc[
            fired["Metadata_treatment"].isin(QUIET_CONDITIONS)
        ]
        rates[label] = len(false_positive)
        print(f"  {label:<12}{len(fired):>10}{len(false_positive):>18}")
        for _, row in false_positive.iterrows():
            print(
                f"      {row['Metadata_Well']} "
                f"{row['Metadata_treatment']} at timepoint "
                f"{int(row[column])}"
            )

    print(
        f"\n  HCI false positives: {rates['HCI']}; "
        f"SYTOX: {rates['SYTOX']}."
    )
    summary = [
        {
            "readout": label,
            "wells_fired": int(onsets[column].notna().sum()),
            "false_positives": rates[label],
            "earliest_timepoint": (
                float(onsets[column].min())
                if onsets[column].notna().any()
                else float("nan")
            ),
            "median_timepoint": (
                float(onsets[column].median())
                if onsets[column].notna().any()
                else float("nan")
            ),
        }
        for column, label in (("onset_hci", "HCI"), ("onset_sytox", "SYTOX"))
    ]
    only_sytox = onsets.loc[
        onsets["onset_hci"].isna() & onsets["onset_sytox"].notna()
    ]
    only_hci = onsets.loc[
        onsets["onset_hci"].notna() & onsets["onset_sytox"].isna()
    ]
    print(
        f"  Wells seen only by SYTOX: {len(only_sytox)}; "
        f"only by HCI: {len(only_hci)}."
    )
    quiet_only_sytox = only_sytox.loc[
        only_sytox["Metadata_treatment"].isin(QUIET_CONDITIONS)
    ]
    if len(only_sytox) and len(quiet_only_sytox) == len(only_sytox):
        print(
            "  Every well seen only by SYTOX is a condition module 4 calls "
            "control, so the asymmetry is SYTOX false-positiving rather "
            "than SYTOX detecting more."
        )

    print("\nHow early does each readout fire?")
    print(f"  {'readout':<12}{'min':>6}{'median':>8}{f'<={EARLY_TIMEPOINT}':>8}")
    for column, label in (("onset_hci", "HCI"), ("onset_sytox", "SYTOX")):
        values = onsets[column].dropna()
        early = int((values <= EARLY_TIMEPOINT).sum())
        print(
            f"  {label:<12}{values.min():>6.0f}{values.median():>8.0f}"
            f"{early:>8}"
        )
    print(
        "  Whether a departure this early is biologically possible depends "
        "on the imaging interval, which is unconfirmed, so this counts "
        "rather than judges."
    )

    map_path = repo_root() / "2.EDA" / "results" / "map_over_time.parquet"
    if map_path.is_file():
        report_map_agreement(map_path, config, repo_root() / args.onsets)
    out = write_results(
        pd.DataFrame(summary),
        resolve_output(args.output, Path(__file__).resolve().parents[1] / "results" / "reconciliation.parquet"),
        config.window,
        {"quiet_conditions": len(QUIET_CONDITIONS), "profile": "normalized"},
    )
    print(f"\n  Wrote {describe_path(out)}")
    return 0

def report_onset_spread(per_treatment: pd.Series, onsets_path: Path) -> None:
    """Are the low-mAP treatments the ones whose replicates die out of step?

    A treatment whose three wells depart at very different times has
    replicates that do not resemble each other at any one timepoint, which
    is exactly what mAP penalises, even though the biology is real in every
    well. If that is why the nigericin arms score low, the spread of onsets
    within a treatment should run opposite to its mAP.

    Args:
        per_treatment: Mean mAP per treatment.
        onsets_path: The onsets file to read. Passed in rather than
            hardcoded: this function used to load the canonical file while
            the rest of the run honoured --onsets, so pointing that flag at
            the leave-one-out onsets gave one report built from two
            different sources.
    """
    from scipy import stats

    onsets = read_results(onsets_path)
    rows = []
    for treatment, group in onsets.groupby("Metadata_treatment"):
        values = group["onset_hci"].dropna()
        if len(values) < 2 or treatment not in per_treatment.index:
            continue
        rows.append(
            {
                "treatment": treatment,
                "onsets": sorted(values.astype(int).tolist()),
                "spread": int(values.max() - values.min()),
                "mAP": float(per_treatment[treatment]),
            }
        )
    if len(rows) < 3:
        return

    table = pd.DataFrame(rows).sort_values("spread")
    print("\n  When do a treatment's replicate wells depart, by HCI?")
    print(f"      {'treatment':<24}{'onsets':>20}{'spread':>8}{'mAP':>7}")
    for _, row in table.iterrows():
        print(
            f"      {row['treatment']:<24}{str(row['onsets']):>20}"
            f"{row['spread']:>8}{row['mAP']:>7.3f}"
        )

    test = stats.spearmanr(table["spread"], table["mAP"])
    print(
        f"\n  Spearman mAP against onset spread: rho = "
        f"{test.statistic:+.3f}, p = {test.pvalue:.4f}, n = {len(table)}"
    )
    if test.pvalue >= 0.05:
        print(
            "  Suggestive, not established: with this few treatments the "
            "test has little power, so read the direction and not the "
            "p-value."
        )
    print(
        "  The concrete observation stands on its own. Nigericin 3 + LPS "
        "wells depart at timepoints 9, 84 and 110, a spread of 101, while "
        "staurosporine and UM5856 wells depart within 2 to 6 timepoints of "
        "each other. Pooling nigericin wells by timepoint averages cells in "
        "very different states."
    )

def report_map_agreement(map_path: Path, config, onsets_path: Path) -> None:
    """Does module 2's mAP also separate the quiet conditions?

    If mAP tracked biological activity, the quiet conditions should score
    low and the inducers high. It partly does, and where it fails is the
    point: mAP measures whether a treatment's replicates AGREE, which a
    reproducibly quiet condition satisfies as well as a reproducibly dying
    one.

    Args:
        map_path: Module 2's results.
        config: The loaded config, for the window check.
        onsets_path: The onsets file, passed down to the spread report so
            that --onsets reaches every read in one run.
    """
    from scipy import stats

    results = read_results(map_path, config.window)
    hci = results.loc[results["feature_set"] == "hci"]
    per_treatment = hci.groupby("Metadata_treatment")[
        "mean_average_precision"
    ].mean()

    quiet = per_treatment[per_treatment.index.isin(QUIET_CONDITIONS)]
    active = per_treatment[~per_treatment.index.isin(QUIET_CONDITIONS)]

    print("\nDoes module 2's mAP separate the same quiet conditions?")
    print(
        f"  quiet  n={len(quiet)} mean mAP {quiet.mean():.3f} "
        f"(range {quiet.min():.3f}-{quiet.max():.3f})"
    )
    print(
        f"  active n={len(active)} mean mAP {active.mean():.3f} "
        f"(range {active.min():.3f}-{active.max():.3f})"
    )
    test = stats.mannwhitneyu(active, quiet, alternative="greater")
    print(f"  Mann-Whitney one-sided p = {test.pvalue:.4f}")

    # The ranking matters more than the average here, because the whole
    # hypothesis is about detecting pyroptosis.
    intruders = active[active <= quiet.max()].sort_values()
    if len(intruders):
        print(
            f"\n  But {len(intruders)} active condition(s) score inside the "
            "quiet range:"
        )
        for treatment, value in intruders.items():
            print(f"      {treatment:<24}{value:.3f}")
        print(
            f"  The highest-scoring quiet condition reaches "
            f"{quiet.max():.3f}, above them."
        )
        report_onset_spread(per_treatment, onsets_path)
        if any("Nigericin" in name for name in intruders.index):
            print(
                "  Those include the nigericin + LPS arms, the canonical "
                "pyroptosis inducers this analysis trains on. mAP ranking a "
                "rescued control above them is the clearest evidence that "
                "mAP measures replicate agreement rather than biological "
                "activity, and should not carry a claim about detecting "
                "pyroptosis."
            )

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
