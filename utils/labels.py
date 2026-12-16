"""Treatment names and death-mode labels.

The death-mode labels are a FIRST PASS and an open scientific question
(see ANALYSIS_PLAN.md, Q4.1). Only three treatments have a confident label:
DMSO is the control, nigericin + LPS is a canonical pyroptosis trigger, and
staurosporine is a canonical apoptosis trigger. Everything else is either
uncertain or is the compound under study, so it is held out of training and
predicted instead. Change DEATH_MODE_LABELS to retrain on a different set.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

#: Death-mode classes the model predicts.
CONTROL = "control"
PYROPTOSIS = "pyroptosis"
APOPTOSIS = "apoptosis"

#: Treatments whose death mode is confident enough to train on.
#: Keys are treatment names as built by `treatment_name`.
DEATH_MODE_LABELS: dict[str, str] = {
    "DMSO": CONTROL,
    "Nigericin_5+LPS_1": PYROPTOSIS,
    "Nigericin_3+LPS_1": PYROPTOSIS,
    "Staurosporin_1": APOPTOSIS,
    "Staurosporin_0.1": APOPTOSIS,
}

#: Treatments held out of training, with the reason.
#: These are predicted by the trained model instead of teaching it.
HELD_OUT_TREATMENTS: dict[str, str] = {
    "UM5856_10": "compound under study; its death mode is the question",
    "UM5856_3": "compound under study; its death mode is the question",
    "UM5856_10+MCC950_10": "rescue arm; labelling it assumes the rescue worked",
    "UM5856_3+MCC950_10": "rescue arm; labelling it assumes the rescue worked",
    "Flagellin_1": "NLRC4 pyroptosis is plausible but unconfirmed in these cells",
    "Flagellin_0.1": "NLRC4 pyroptosis is plausible but unconfirmed in these cells",
    "Thapsigargin_1": "ER stress; the resulting death mode is unconfirmed",
    "Thapsigargin_0.1": "ER stress; the resulting death mode is unconfirmed",
}


@dataclass(frozen=True)
class LabelSummary:
    """Counts of wells per label, for a log line or a report."""

    trainable_wells: int
    held_out_wells: int
    per_label: dict[str, int]
    per_treatment: dict[str, int]


def _format_dose(dose: float) -> str:
    """Format a dose without a trailing .0, so 10.0 becomes 10."""
    text = f"{float(dose):g}"
    return text


def treatment_name(row: pd.Series) -> str:
    """Build one treatment name from the inducer and inhibitor columns.

    DMSO in an inducer or inhibitor column means "no treatment there", so it
    is dropped unless every column is DMSO, which is the control.

    Args:
        row: A row with the Metadata_Inducer1/2 and Metadata_Inhibitor columns.

    Returns:
        A name such as "DMSO", "Nigericin_5+LPS_1" or "UM5856_10+MCC950_10".
    """
    parts: list[str] = []
    for name_col, dose_col in (
        ("Metadata_Inducer1", "Metadata_Inducer1_dose"),
        ("Metadata_Inducer2", "Metadata_Inducer2_dose"),
        ("Metadata_Inhibitor", "Metadata_Inhibitor_dose"),
    ):
        name = row.get(name_col)
        if name is None or pd.isna(name) or str(name) == "DMSO":
            continue
        parts.append(f"{name}_{_format_dose(row[dose_col])}")
    return "+".join(parts) if parts else "DMSO"


def add_treatment_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Add Metadata_treatment and Metadata_death_mode columns.

    Metadata_death_mode is the first-pass label, or None when the treatment
    is held out of training.

    Args:
        frame: Profiles carrying the treatment metadata columns.

    Returns:
        A copy with the two columns added.
    """
    out = frame.copy()
    out["Metadata_treatment"] = out.apply(treatment_name, axis=1)
    out["Metadata_death_mode"] = out["Metadata_treatment"].map(DEATH_MODE_LABELS)
    unknown = sorted(
        set(out["Metadata_treatment"])
        - set(DEATH_MODE_LABELS)
        - set(HELD_OUT_TREATMENTS)
    )
    if unknown:
        raise ValueError(
            f"Treatments {unknown} are in neither DEATH_MODE_LABELS nor "
            "HELD_OUT_TREATMENTS. Add them to utils/labels.py so no well is "
            "silently dropped."
        )
    return out


def summarize_labels(frame: pd.DataFrame) -> LabelSummary:
    """Count wells per label and per treatment.

    Args:
        frame: Profiles with Metadata_treatment and Metadata_death_mode.

    Returns:
        A LabelSummary of well counts.
    """
    wells = frame.drop_duplicates("Metadata_Well")
    labelled = wells["Metadata_death_mode"].notna()
    return LabelSummary(
        trainable_wells=int(labelled.sum()),
        held_out_wells=int((~labelled).sum()),
        per_label=wells.loc[labelled, "Metadata_death_mode"].value_counts().to_dict(),
        per_treatment=wells["Metadata_treatment"].value_counts().to_dict(),
    )
