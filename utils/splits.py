"""First-pass train/test split for the death-mode model.

The split is by WELL, never by row. Rows from the same well at neighbouring
timepoints are nearly identical, so a row-wise split would let the model
memorize a well and report an accuracy that does not generalize.

This is a first pass, meant to be changed:
  - Treatments with a confident death mode are split into train and test.
  - Treatments that are uncertain, or that are the compound under study,
    go to a separate "held out" set, which the trained model predicts.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from utils.labels import HELD_OUT_TREATMENTS


@dataclass
class WellSplit:
    """Wells assigned to each part of the split.

    Attributes:
        train: Wells used to fit the model.
        test: Wells held back to score the model, with known labels.
        held_out: Wells whose death mode is unknown or under study.
        seed: Random seed used, so the split can be reproduced.
        notes: Anything a reader should know about this split.
    """

    train: list[str] = field(default_factory=list)
    test: list[str] = field(default_factory=list)
    held_out: list[str] = field(default_factory=list)
    seed: int = 0
    notes: str = ""

    def assignment(self) -> dict[str, str]:
        """Return a well -> part mapping."""
        mapping = {well: "train" for well in self.train}
        mapping.update({well: "test" for well in self.test})
        mapping.update({well: "held_out" for well in self.held_out})
        return mapping

    def to_json(self, path: Path) -> Path:
        """Write the split to disk so every module uses the same one."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(asdict(self), handle, indent=2, sort_keys=True)
        return path

    @classmethod
    def from_json(cls, path: Path) -> "WellSplit":
        """Read a split written by `to_json`."""
        with path.open("r", encoding="utf-8") as handle:
            return cls(**json.load(handle))


def make_well_split(
    frame: pd.DataFrame,
    seed: int = 0,
    test_wells_per_treatment: int = 1,
) -> WellSplit:
    """Split wells into train, test and held out.

    One well per labelled treatment goes to the test set, so every treatment
    is represented on both sides. With only 3 wells per treatment, this is the
    largest test set that still leaves 2 wells per treatment to train on.

    Args:
        frame: Profiles with Metadata_Well, Metadata_treatment and
            Metadata_death_mode (see utils.labels.add_treatment_columns).
        seed: Random seed, so the choice of test well is reproducible.
        test_wells_per_treatment: How many wells of each labelled treatment
            to hold back for testing.

    Returns:
        A WellSplit.

    Raises:
        ValueError: When a labelled treatment has too few wells to split, or
            when a death-mode class ends up with no training well.
    """
    required = {"Metadata_Well", "Metadata_treatment", "Metadata_death_mode"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            f"Missing columns {sorted(missing)}. "
            "Call utils.labels.add_treatment_columns first."
        )

    wells = (
        frame[["Metadata_Well", "Metadata_treatment", "Metadata_death_mode"]]
        .drop_duplicates("Metadata_Well")
        .sort_values("Metadata_Well")
    )

    rng = np.random.default_rng(seed)
    train: list[str] = []
    test: list[str] = []
    held_out: list[str] = []

    for treatment, group in wells.groupby("Metadata_treatment", sort=True):
        treatment_wells = sorted(group["Metadata_Well"])
        if group["Metadata_death_mode"].isna().all():
            held_out.extend(treatment_wells)
            continue
        if len(treatment_wells) <= test_wells_per_treatment:
            raise ValueError(
                f"Treatment {treatment!r} has {len(treatment_wells)} well(s), "
                f"too few to hold {test_wells_per_treatment} back for testing."
            )
        chosen = rng.choice(
            treatment_wells, size=test_wells_per_treatment, replace=False
        )
        chosen_set = set(chosen.tolist())
        test.extend(sorted(chosen_set))
        train.extend([w for w in treatment_wells if w not in chosen_set])

    train_labels = wells.loc[
        wells["Metadata_Well"].isin(train), "Metadata_death_mode"
    ].dropna()
    missing_classes = set(wells["Metadata_death_mode"].dropna()) - set(train_labels)
    if missing_classes:
        raise ValueError(
            f"Death-mode class(es) {sorted(missing_classes)} have no training "
            "well. Lower test_wells_per_treatment or relabel treatments."
        )

    return WellSplit(
        train=sorted(train),
        test=sorted(test),
        held_out=sorted(held_out),
        seed=seed,
        notes=(
            "First pass. Split by well, never by row. "
            f"{test_wells_per_treatment} well(s) per labelled treatment held "
            "back for testing. Held-out treatments: "
            + "; ".join(f"{k} ({v})" for k, v in sorted(HELD_OUT_TREATMENTS.items()))
        ),
    )


def add_split_column(frame: pd.DataFrame, split: WellSplit) -> pd.DataFrame:
    """Add a Metadata_split column of train / test / held_out.

    Args:
        frame: Profiles with a Metadata_Well column.
        split: The well split to apply.

    Returns:
        A copy with the column added.

    Raises:
        ValueError: When a well in the data is not in the split, which would
            silently drop it from every analysis.
    """
    assignment = split.assignment()
    out = frame.copy()
    out["Metadata_split"] = out["Metadata_Well"].map(assignment)
    unassigned = sorted(set(out.loc[out["Metadata_split"].isna(), "Metadata_Well"]))
    if unassigned:
        raise ValueError(
            f"Wells {unassigned} are not in the split. "
            "Rebuild the split from the same profile file."
        )
    return out
