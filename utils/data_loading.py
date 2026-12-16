"""Load the aggregate profiles and split their columns into feature groups.

A row of the aggregate profiles is one well x field of view (FOV) x timepoint.
Analysis is well level, so `aggregate_fovs` collapses the FOVs into one row
per well x timepoint when that is what a module wants.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from utils.config import AnalysisWindow, Config, load_config

METADATA_PREFIX = "Metadata_"

#: Channel names as they appear in CellProfiler feature names.
ALL_CHANNELS = ("CL488", "CL640", "NucleoLive", "SYTOXGreen")

#: Columns that identify a row.
KEY_COLUMNS = ("Metadata_Well", "Metadata_FOV", "Metadata_Time")

#: Columns that describe the treatment of a well.
TREATMENT_COLUMNS = (
    "Metadata_Inducer1",
    "Metadata_Inducer1_dose",
    "Metadata_Inducer1_unit",
    "Metadata_Inducer2",
    "Metadata_Inducer2_dose",
    "Metadata_Inducer2_unit",
    "Metadata_Inhibitor",
    "Metadata_Inhibitor_dose",
    "Metadata_Inhibitor_unit",
)

_PROFILE_FILES = {
    "feature_selected": "aggregate_profiles_from_feature_selected.parquet",
    "normalized": "aggregate_profiles_from_normalized.parquet",
}


def profile_path(config: Config, profile: str | None = None) -> Path:
    """Return the path of a profile parquet file.

    Args:
        config: Loaded configuration.
        profile: "feature_selected" or "normalized". Defaults to the
            default_profile in the config.

    Returns:
        Path to the parquet file.

    Raises:
        ValueError: When profile is not a known name.
        FileNotFoundError: When the file is not in data/.
    """
    name = profile or config.default_profile
    if name not in _PROFILE_FILES:
        raise ValueError(
            f"Unknown profile {name!r}. Choose one of {sorted(_PROFILE_FILES)}."
        )
    path = config.aggregate_dir / config.plate / _PROFILE_FILES[name]
    if not path.is_file():
        raise FileNotFoundError(
            f"Profile not found: {path}. "
            "Run: bash 0.download_data/download_data.sh"
        )
    return path


def list_columns(config: Config, profile: str | None = None) -> list[str]:
    """Return every column name without reading the data rows."""
    import pyarrow.parquet as pq

    return list(pq.ParquetFile(profile_path(config, profile)).schema_arrow.names)


def feature_columns(columns: list[str]) -> list[str]:
    """Return the morphology feature columns (everything not metadata)."""
    return [c for c in columns if not c.startswith(METADATA_PREFIX)]


def metadata_columns(columns: list[str]) -> list[str]:
    """Return the metadata columns."""
    return [c for c in columns if c.startswith(METADATA_PREFIX)]


def channel_of(feature: str) -> str | None:
    """Return the channel a feature was measured in, or None for shape features.

    Args:
        feature: A CellProfiler feature name.

    Returns:
        The channel name, or None when the feature names no channel
        (shape features such as Nuclei_AreaShape_Area).

    Raises:
        ValueError: When a feature names more than one channel, which would
            make the channel split ambiguous.
    """
    hits = [channel for channel in ALL_CHANNELS if channel in feature]
    if not hits:
        return None
    if len(hits) > 1:
        raise ValueError(
            f"Feature {feature!r} names several channels ({hits}); "
            "it cannot be assigned to one channel group."
        )
    return hits[0]


def group_features_by_channel(features: list[str]) -> dict[str, list[str]]:
    """Group features by channel, with shape-only features under 'shape'.

    Args:
        features: Feature column names.

    Returns:
        A mapping of channel name (or "shape") to its feature names.
    """
    groups: dict[str, list[str]] = {"shape": []}
    for channel in ALL_CHANNELS:
        groups[channel] = []
    for feature in features:
        channel = channel_of(feature)
        groups["shape" if channel is None else channel].append(feature)
    return groups


def feature_sets(config: Config, features: list[str]) -> dict[str, list[str]]:
    """Build the feature sets the hypothesis compares.

    Args:
        config: Loaded configuration, which defines which channels are HCI.
        features: Feature column names.

    Returns:
        A mapping with keys "hci", "single_marker", "shape", "all" and
        "hci_and_single_marker".
    """
    groups = group_features_by_channel(features)
    hci = [f for channel in config.hci_channels for f in groups.get(channel, [])]
    single = [
        f for channel in config.single_marker_channels for f in groups.get(channel, [])
    ]
    return {
        "hci": hci,
        "single_marker": single,
        "shape": groups["shape"],
        "hci_and_single_marker": hci + single,
        "all": list(features),
    }


def load_profiles(
    config: Config,
    profile: str | None = None,
    columns: list[str] | None = None,
    apply_window: bool = True,
) -> pd.DataFrame:
    """Load an aggregate profile file.

    Args:
        config: Loaded configuration.
        profile: "feature_selected" or "normalized".
        columns: Columns to read. Reads every column when None. When given,
            the key columns are added so the window and FOV handling work.
        apply_window: Whether to cut the rows to the shared analysis window.

    Returns:
        A dataframe of well x FOV x timepoint rows, with Metadata_Time as int.
    """
    path = profile_path(config, profile)
    read_columns = None
    if columns is not None:
        read_columns = list(dict.fromkeys(list(KEY_COLUMNS) + list(columns)))

    frame = pd.read_parquet(path, columns=read_columns)
    frame["Metadata_Time"] = frame["Metadata_Time"].astype(int)

    if apply_window:
        frame = restrict_to_window(frame, config.window)
    return frame


def restrict_to_window(frame: pd.DataFrame, window: AnalysisWindow) -> pd.DataFrame:
    """Keep only the rows inside the analysis window.

    Args:
        frame: Profiles with a Metadata_Time column.
        window: The shared analysis window.

    Returns:
        The rows whose timepoint is inside the window, as a copy.

    Raises:
        ValueError: When the window leaves no rows, which means the window
            and the data disagree about the timepoint range.
    """
    time = frame["Metadata_Time"].astype(int)
    keep = (time >= window.start_timepoint) & (time <= window.end_timepoint)
    out = frame.loc[keep].copy()
    if out.empty:
        raise ValueError(
            f"The analysis window ({window.label()}) removed every row. "
            f"The data covers timepoints {time.min()}-{time.max()}."
        )
    return out


def aggregate_fovs(
    frame: pd.DataFrame,
    features: list[str],
    method: str = "median",
) -> pd.DataFrame:
    """Collapse the fields of view into one row per well x timepoint.

    The profiles hold 4 FOVs per well. FOVs within a well are not independent,
    so treating them as replicates inflates the sample size. Collapsing them
    makes the well the unit, which matches the well-level scope.

    Args:
        frame: Profiles with Metadata_Well, Metadata_FOV and Metadata_Time.
        features: Feature columns to aggregate.
        method: "median" or "mean".

    Returns:
        One row per well x timepoint, carrying the treatment metadata, the
        aggregated features, and Metadata_n_fov (how many FOVs contributed).

    Raises:
        ValueError: When method is not median or mean.
    """
    if method not in {"median", "mean"}:
        raise ValueError(f"method must be 'median' or 'mean', got {method!r}")

    group_keys = ["Metadata_Well", "Metadata_Time"]
    present_features = [f for f in features if f in frame.columns]

    grouped = frame.groupby(group_keys, observed=True)
    aggregated = grouped[present_features].agg(method)
    counts = grouped["Metadata_FOV"].nunique().rename("Metadata_n_fov")

    # Treatment metadata is constant within a well, so take the first value.
    treatment_cols = [c for c in TREATMENT_COLUMNS if c in frame.columns]
    pieces = [grouped[treatment_cols].first()] if treatment_cols else []
    pieces.extend([counts, aggregated])

    # Concatenate once. Assigning columns one at a time onto a frame that is
    # thousands of columns wide fragments it and is slow.
    return pd.concat(pieces, axis=1).reset_index()


def drop_degenerate_features(
    frame: pd.DataFrame,
    features: list[str],
    max_missing_fraction: float = 0.0,
    verbose: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Drop features that cannot be compared between wells.

    Two kinds are removed:

    constant   The feature has the same value in every row, so it carries no
               information. CellProfiler's AreaShape_NormalizedMoment_0_0,
               _0_1 and _1_0 are constant by definition, so standardizing
               them divides by zero and they arrive as all-NaN.
    missing    The feature is missing in more than max_missing_fraction of
               rows, so filling it would invent most of its values.

    Args:
        frame: Profiles.
        features: Feature columns to check.
        max_missing_fraction: Fraction of missing values a feature may have
            and still be kept. 0.0 keeps only fully observed features.
        verbose: Whether to print what was dropped.

    Returns:
        The frame with the bad feature columns removed, and the list of
        features that were kept.
    """
    present = [f for f in features if f in frame.columns]
    values = frame[present]

    missing_fraction = values.isna().mean()
    too_missing = set(missing_fraction[missing_fraction > max_missing_fraction].index)

    # A feature with no spread cannot separate wells. nunique ignores NaN,
    # so an all-NaN feature reports 0 and is caught here too.
    n_unique = values.nunique(dropna=True)
    constant = set(n_unique[n_unique <= 1].index)

    dropped = sorted(too_missing | constant)
    kept = [f for f in present if f not in too_missing and f not in constant]

    if verbose and dropped:
        print(
            f"Dropped {len(dropped)} unusable feature(s): "
            f"{len(constant)} constant, "
            f"{len(too_missing - constant)} too often missing."
        )
        preview = ", ".join(dropped[:3])
        if len(dropped) > 3:
            preview += f", ... (+{len(dropped) - 3} more)"
        print(f"  {preview}")

    return frame.drop(columns=dropped), kept
