"""Is a thin grouping-floor estimate BIASED, or merely noisy?

The audit tells the reader that too few block shuffles "UNDERESTIMATES"
the floor and so inflates every gain. That wording came from one
comparison: 3 shuffles gave 0.478 against 15 shuffles' 0.524.

But regenerating the two-class table moved the floor the OTHER way, from
0.828 at 5 shuffles to 0.776 at 15. One observation in each direction is
not a bias, so this measures it: estimate the floor many times at each
shuffle count and look at both the mean and the spread.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "4.predicting_cell_death_mode" / "scripts"))

from two_class_death_mode import lab, sets, score, shuffle_labels_by_block  # noqa: E402

times = sorted(lab.Metadata_Time.unique())
times = [t for t in times if t < 100][::12]
print(f"{len(times)} timepoints, HCI features, early window\n")

rows = []
for n_shuffles in (3, 5, 10, 15, 30):
    for repeat in range(12):
        base = 1000 * repeat + 7
        floors = []
        for t in times:
            at = lab.loc[lab.Metadata_Time == t]
            shuffled = [
                shuffle_labels_by_block(at, base + r) for r in range(n_shuffles)
            ]
            floors.append(
                float(np.mean([score(s, sets["hci"]) for s in shuffled]))
            )
        rows.append({"n_shuffles": n_shuffles, "floor": float(np.mean(floors))})

frame = pd.DataFrame(rows)
print(f"  {'shuffles':>9}{'mean floor':>12}{'sd':>9}{'min':>8}{'max':>8}")
for n, group in frame.groupby("n_shuffles"):
    print(
        f"  {n:>9}{group.floor.mean():>12.3f}{group.floor.std():>9.3f}"
        f"{group.floor.min():>8.3f}{group.floor.max():>8.3f}"
    )

reference = frame.loc[frame.n_shuffles == 30, "floor"].mean()
print(f"\n  Taking 30 shuffles as the reference ({reference:.3f}):")
for n, group in frame.groupby("n_shuffles"):
    bias = group.floor.mean() - reference
    print(f"    {n:>3} shuffles: bias {bias:+.3f}, spread {group.floor.std():.3f}")
print(
    "\n  A bias small against the spread means a thin estimate is NOISY,\n"
    "  not systematically low, and the audit's wording is wrong."
)
