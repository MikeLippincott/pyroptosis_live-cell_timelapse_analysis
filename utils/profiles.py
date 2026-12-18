"""Small helpers shared by the analysis notebooks.

Only code that several notebooks genuinely share lives here: locating the
profile files, turning FOV-level rows into well-level rows, labelling
treatments, describing features, reading the analysis window and calling R.
The scientific reasoning stays visible in the notebooks themselves.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

CHANNELS = ("CL488", "CL640", "NucleoLive", "SYTOXGreen")
HCI_CHANNELS = ("CL488", "CL640", "NucleoLive")

# Nominal imaging interval. Source: MeasurementProtocol.xml on the NAS,
# Interval="PT10M" Iteration="288". Actual per-frame timestamps are not in the
# aggregate profiles, so elapsed time derived from this is nominal.
MINUTES_PER_TIMEPOINT = 10.0

PROJECT_SUBPATH = Path(
    "live_cell_timelapse_pyroptosis_project_data/processed_data/12.aggregate_profiles/plate_2"
)
PROFILE_FILES = {
    "feature_selected": "aggregate_profiles_from_feature_selected.parquet",
    "normalized": "aggregate_profiles_from_normalized.parquet",
}


def profile_path(kind: str, root_dir: Path, nas_dir: Path | None = None) -> Path:
    """Locate a profile file, preferring the NAS and falling back to data/.

    Args:
        kind: ``"feature_selected"`` or ``"normalized"``.
        root_dir: Repository root.
        nas_dir: Mount point returned by ``nas_path_check``.

    Returns:
        Path to the parquet file.

    Raises:
        FileNotFoundError: If neither location holds the file.
    """
    name = PROFILE_FILES[kind]
    candidates = []
    if nas_dir is not None:
        candidates.append(Path(nas_dir) / PROJECT_SUBPATH / name)
    candidates.append(Path(root_dir) / "data" / "12.aggregate_profiles" / "plate_2" / name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"{name} not found in: {[str(c) for c in candidates]}")


def load_window(root_dir: Path) -> dict:
    """Read the active analysis window from config/analysis_window.json."""
    return json.loads((Path(root_dir) / "config" / "analysis_window.json").read_text())


def apply_window(df: pd.DataFrame, window: dict, time_col: str = "Metadata_Time") -> pd.DataFrame:
    """Keep rows whose timepoint lies inside the analysis window (inclusive)."""
    keep = df[time_col].between(window["start_timepoint"], window["end_timepoint"])
    return df.loc[keep].copy()


def minutes_since_first_frame(timepoint: pd.Series | np.ndarray) -> pd.Series | np.ndarray:
    """Nominal minutes elapsed since frame 1. Not minutes since treatment."""
    return (timepoint - 1) * MINUTES_PER_TIMEPOINT


# --------------------------------------------------------------------------
# Treatments and wells
# --------------------------------------------------------------------------


def label_treatments(meta: pd.DataFrame) -> pd.DataFrame:
    """Add readable treatment, dose, condition and class columns to well metadata.

    Class assignment follows ANALYSIS_PLAN.md section 3.1. Treatment identity is
    the label; it is not a measured death mode.
    """
    out = meta.copy()
    inducer1 = out["Metadata_Inducer1"].astype(str).replace({"Staurosporin": "Staurosporine"})
    lps = out["Metadata_Inducer2"].astype(str).eq("LPS")
    mcc = out["Metadata_Inhibitor"].astype(str).eq("MCC950")
    treatment = inducer1.where(~lps, inducer1 + "+LPS")
    treatment = treatment.where(~mcc, treatment + "+MCC950")
    out["treatment"] = treatment
    out["dose"] = out["Metadata_Inducer1_dose"].astype(float)
    out["dose_unit"] = out["Metadata_Inducer1_unit"].astype(str)
    out["condition"] = np.where(
        inducer1.eq("DMSO"),
        "DMSO",
        treatment + " " + out["dose"].map(lambda d: f"{d:g}") + " " + out["dose_unit"],
    )
    class_map = {
        "Nigericin+LPS": "pyroptosis",
        "Staurosporine": "apoptosis",
        "DMSO": "control",
        "Flagellin": "pyroptosis",
        "Thapsigargin": "apoptosis",
    }
    out["treatment_class"] = out["treatment"].map(class_map).fillna("unassigned")
    out["role"] = np.where(out["treatment_class"].eq("unassigned"), "secondary", "primary")
    pos = out["Metadata_Well"].map(well_position).apply(pd.Series)
    return pd.concat([out, pos], axis=1)


def well_position(well: str) -> dict:
    """Split a well name such as ``"G3"`` into numeric row and column."""
    match = re.fullmatch(r"([A-Z]+)(\d+)", well)
    if match is None:
        raise ValueError(f"unrecognised well name: {well!r}")
    row_letters, col = match.groups()
    row = 0
    for ch in row_letters:
        row = row * 26 + (ord(ch) - 64)
    return {"plate_row": row, "plate_col": int(col), "row_letter": row_letters}


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------


def describe_features(feature_cols: list[str]) -> pd.DataFrame:
    """Build a feature manifest from CellProfiler feature names.

    Names follow ``Compartment_Category_Measurement[_Channel]``. Every grouping
    is read from the name itself and nothing is inferred from values.

    Columns:
        compartment: Cells, Cytoplasm or Nuclei.
        category: AreaShape, Intensity, Texture, Granularity, RadialDistribution
            or Neighbors.
        channel: the stain named in the feature, or empty for shape/neighbour
            features that are not channel-specific.
        family: shape, texture_intensity or context.
        id_like: True for features that are object identifiers, not biology.
        in_hci / in_sytox: membership in the two modality feature sets.
        nuclear: True for Nuclei-compartment features.
    """
    rows = []
    for name in feature_cols:
        tokens = name.split("_")
        channels = [t for t in tokens if t in CHANNELS]
        category = tokens[1]
        family = {
            "AreaShape": "shape",
            "Neighbors": "context",
        }.get(category, "texture_intensity")
        id_like = "ObjectNumber" in name
        channel = channels[0] if channels else ""
        rows.append(
            {
                "feature": name,
                "compartment": tokens[0],
                "category": category,
                "channel": channel,
                "family": family,
                "id_like": id_like,
                "nuclear": tokens[0] == "Nuclei",
                "in_sytox": channel == "SYTOXGreen" and not id_like,
                "in_hci": channel != "SYTOXGreen" and not id_like,
            }
        )
    return pd.DataFrame(rows)


def feature_sets(manifest: pd.DataFrame) -> dict[str, list[str]]:
    """The modality and ablation feature sets from ANALYSIS_PLAN.md section 6.3."""
    usable = manifest.loc[~manifest["id_like"]]
    hci = usable.loc[usable["in_hci"]]
    return {
        "hci_all": hci["feature"].tolist(),
        "hci_nuclear": hci.loc[hci["nuclear"], "feature"].tolist(),
        "hci_non_nuclear": hci.loc[~hci["nuclear"], "feature"].tolist(),
        "hci_shape": hci.loc[hci["family"] == "shape", "feature"].tolist(),
        "hci_texture_intensity": hci.loc[hci["family"] == "texture_intensity", "feature"].tolist(),
        "sytox": usable.loc[usable["in_sytox"], "feature"].tolist(),
        "hci_and_sytox": usable["feature"].tolist(),
    }


# --------------------------------------------------------------------------
# FOV rows -> well rows
# --------------------------------------------------------------------------

META_KEEP = [
    "Metadata_Well",
    "Metadata_Inducer1",
    "Metadata_Inducer1_dose",
    "Metadata_Inducer1_unit",
    "Metadata_Inducer2",
    "Metadata_Inducer2_dose",
    "Metadata_Inducer2_unit",
    "Metadata_Inhibitor",
    "Metadata_Inhibitor_dose",
    "Metadata_Inhibitor_unit",
]


def aggregate_fov_to_well(fov: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Average FOV-level profiles into one row per well and timepoint.

    The unit of analysis in this repository is the well. The aggregate profiles
    hold one row per well x FOV x timepoint, so FOVs are technical replicates
    inside a well and are averaged here. ``n_fov`` and ``n_cells`` (summed
    ``Metadata_single_cell_count``) are kept so the averaging stays auditable.

    Averaging is unweighted: the aggregation method used upstream is not
    recorded in the file, so a cell-weighted mean would claim more than is known.
    """
    keys = ["Metadata_Well", "Metadata_Time"]
    feats = fov.groupby(keys, sort=True)[feature_cols].mean()
    counts = fov.groupby(keys, sort=True).agg(
        n_fov=("Metadata_FOV", "nunique"),
        n_cells=("Metadata_single_cell_count", "sum"),
    )
    meta = fov[META_KEEP].drop_duplicates("Metadata_Well").set_index("Metadata_Well")
    out = pd.concat([counts, feats], axis=1).reset_index()
    out = out.merge(meta.reset_index(), on="Metadata_Well", how="left")
    return out


# --------------------------------------------------------------------------
# R figures
# --------------------------------------------------------------------------


def run_r(code: str) -> None:
    """Run an R snippet with Rscript, raising with R's own message on failure.

    R has ggplot2, dplyr and patchwork here but no arrow package, so notebooks
    hand R a tidy CSV (the figure's source data) rather than parquet.
    """
    proc = subprocess.run(
        ["Rscript", "--vanilla", "-"], input=code, text=True, capture_output=True, check=False
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Rscript failed:\n{proc.stderr}")
    if proc.stderr.strip():
        print(proc.stderr.strip())
