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

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from utils.config import load_config, repo_root  # noqa: E402
from utils.results import read_results  # noqa: E402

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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
