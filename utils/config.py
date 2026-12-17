"""Configuration and the shared analysis window.

Every module reads its settings from here, so a change in one place applies
everywhere. The analysis window is the clearest example: module 1 measures
photobleaching and phototoxicity, writes its recommendation to
config/analysis_window.yaml, and all later modules then use that range.
"""

from __future__ import annotations

import datetime as _dt
import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

CONFIG_DIR_NAME = "config"
CONFIG_FILE_NAME = "analysis_config.yaml"
WINDOW_FILE_NAME = "analysis_window.yaml"


def repo_root() -> Path:
    """Return the repository root, found from this file's location."""
    return Path(__file__).resolve().parent.parent


def _config_dir() -> Path:
    """Return the config directory.

    PYROPTOSIS_CONFIG_DIR overrides it. That exists so a test can exercise
    the window round trip without writing into the real config directory,
    where the file it leaves behind would silently retune every module.
    """
    override = os.environ.get("PYROPTOSIS_CONFIG_DIR")
    if override:
        return Path(override)
    return repo_root() / CONFIG_DIR_NAME


@dataclass(frozen=True)
class AnalysisWindow:
    """The inclusive range of timepoints that every module analyzes.

    Attributes:
        start_timepoint: First timepoint to keep, 1-indexed and inclusive.
        end_timepoint: Last timepoint to keep, inclusive.
        source: Where the window came from, for provenance in figures.
        reason: Why the window was cut, if it was.
    """

    start_timepoint: int
    end_timepoint: int
    source: str = "unknown"
    reason: str = ""

    def __post_init__(self) -> None:
        if self.start_timepoint < 1:
            raise ValueError(
                f"start_timepoint must be 1 or more, got {self.start_timepoint}"
            )
        if self.end_timepoint < self.start_timepoint:
            raise ValueError(
                f"end_timepoint ({self.end_timepoint}) is before "
                f"start_timepoint ({self.start_timepoint})"
            )

    @property
    def n_timepoints(self) -> int:
        """Number of timepoints in the window."""
        return self.end_timepoint - self.start_timepoint + 1

    def label(self) -> str:
        """Return a short string for a figure caption."""
        return (
            f"timepoints {self.start_timepoint}-{self.end_timepoint} "
            f"(n={self.n_timepoints}; {self.source})"
        )


class Config:
    """Loaded configuration, with the analysis window resolved.

    The window comes from config/analysis_window.yaml when that file exists,
    and from the analysis_window block of analysis_config.yaml otherwise.
    """

    def __init__(self, raw: dict[str, Any], window: AnalysisWindow) -> None:
        self._raw = raw
        self.window = window

    def __repr__(self) -> str:
        return f"Config(window={self.window.label()!r})"

    # -- raw access -----------------------------------------------------

    # -- real time ------------------------------------------------------

    @property
    def minutes_per_timepoint(self) -> float | None:
        """Minutes between frames, or None when it is not confirmed.

        Returns None unless the config sets
        minutes_per_timepoint_is_confirmed, so an unconfirmed guess can
        never silently become an axis label or a claim in hours. The value
        comes from the microscope's acquisition protocol; see the comment
        in config/analysis_config.yaml.
        """
        if not self.get("time", "minutes_per_timepoint_is_confirmed", default=False):
            return None
        value = self.get("time", "minutes_per_timepoint")
        return None if value is None else float(value)

    def hours(self, timepoints: float) -> float | None:
        """Convert a count of timepoints to hours, or None if unconfirmed.

        Args:
            timepoints: How many frames.

        Returns:
            The elapsed hours, or None when the interval is not confirmed.
        """
        minutes = self.minutes_per_timepoint
        return None if minutes is None else timepoints * minutes / 60.0

    def time_label(self, timepoints: float) -> str:
        """Describe a timepoint count, adding hours when they are known.

        Args:
            timepoints: How many frames.

        Returns:
            Something like "tp 69 (11.5 h)", or "tp 69" when the interval
            is not confirmed.
        """
        elapsed = self.hours(timepoints)
        if elapsed is None:
            return f"tp {timepoints:g}"
        return f"tp {timepoints:g} ({elapsed:.1f} h)"

    def get(self, *keys: str, default: Any = None) -> Any:
        """Return a nested config value, or default when any key is missing."""
        node: Any = self._raw
        for key in keys:
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node

    # -- resolved paths -------------------------------------------------

    @property
    def aggregate_dir(self) -> Path:
        """Directory holding the downloaded aggregate profiles."""
        raw_path = Path(self.get("data", "aggregate_dir", default="data/12.aggregate_profiles"))
        return raw_path if raw_path.is_absolute() else repo_root() / raw_path

    @property
    def plate(self) -> str:
        """Plate directory name, for example plate_2."""
        return str(self.get("data", "plate", default="plate_2"))

    @property
    def default_profile(self) -> str:
        """Which profile file modules load by default."""
        return str(self.get("data", "default_profile", default="feature_selected"))

    # -- channels -------------------------------------------------------

    @property
    def hci_channels(self) -> list[str]:
        """Channels treated as high-content imaging (HCI) stains."""
        channels = list(self.get("channels", "hci", default=["CL488", "CL640", "NucleoLive"]))
        if self.get("channels", "hci_excludes_nucleolive", default=False):
            channels = [c for c in channels if c != "NucleoLive"]
        return channels

    @property
    def single_marker_channels(self) -> list[str]:
        """Channels treated as the single-marker comparison, normally SYTOX."""
        return list(self.get("channels", "single_marker", default=["SYTOXGreen"]))



def load_config(config_path: Path | None = None) -> Config:
    """Load the shared config and resolve the analysis window.

    Args:
        config_path: Path to analysis_config.yaml. Defaults to the
            config/ directory at the repository root.

    Returns:
        A Config with .window already resolved.

    Raises:
        FileNotFoundError: When the config file does not exist.
    """
    path = config_path or (_config_dir() / CONFIG_FILE_NAME)
    if not path.is_file():
        raise FileNotFoundError(
            f"Config file not found: {path}. "
            "It should be committed at config/analysis_config.yaml."
        )
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return Config(raw, _resolve_window(raw))


def _resolve_window(raw: dict[str, Any]) -> AnalysisWindow:
    """Return the window from the override file, else the config fallback."""
    override = _config_dir() / WINDOW_FILE_NAME
    if override.is_file():
        with override.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        return AnalysisWindow(
            start_timepoint=int(data["start_timepoint"]),
            end_timepoint=int(data["end_timepoint"]),
            source=str(data.get("source", "config/analysis_window.yaml")),
            reason=str(data.get("reason", "")),
        )
    fallback = raw.get("analysis_window") or {}
    return AnalysisWindow(
        start_timepoint=int(fallback.get("start_timepoint", 1)),
        end_timepoint=int(fallback.get("end_timepoint", 288)),
        source=str(fallback.get("source", "analysis_config.yaml fallback")),
        reason=str(fallback.get("reason", "")),
    )


def write_analysis_window(
    start_timepoint: int,
    end_timepoint: int,
    source: str,
    reason: str,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write the analysis window that all later modules will use.

    Module 1 calls this after measuring photobleaching and phototoxicity.

    Args:
        start_timepoint: First timepoint to keep, 1-indexed and inclusive.
        end_timepoint: Last timepoint to keep, inclusive.
        source: Which module or person set the window.
        reason: Why the window was cut to this range.
        extra: Optional supporting numbers to record alongside it.

    Returns:
        The path that was written.
    """
    # Validate before writing, so a bad window never reaches the other modules.
    window = AnalysisWindow(start_timepoint, end_timepoint, source, reason)
    payload: dict[str, Any] = {
        "start_timepoint": window.start_timepoint,
        "end_timepoint": window.end_timepoint,
        "source": window.source,
        "reason": window.reason,
        "written_at": _dt.datetime.now().isoformat(timespec="seconds"),
    }
    if extra:
        payload["evidence"] = extra

    path = _config_dir() / WINDOW_FILE_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write(
            "# Analysis window used by every module.\n"
            "# Written by a module, but safe to edit by hand: edit the\n"
            "# timepoints and every module picks up the change on its next run.\n"
        )
        yaml.safe_dump(payload, handle, default_flow_style=False, sort_keys=False)
    return path


def narrowed_timepoints(
    window: AnalysisWindow,
    available: Iterable[int],
    max_timepoint: int | None = None,
    time_step: int = 1,
) -> list[int]:
    """The timepoints a script should score, honouring the configured window.

    Scripts under module 4 were hardcoding a cutoff of 69 or 100, which
    silently ignored the window in force. That defeats the point of carrying
    one tunable window in an intermediate file: changing the file changed
    nothing for those scripts. This is the one place that decision lives.

    Args:
        window: The analysis window in force.
        available: Timepoints present in the data.
        max_timepoint: Narrow further than the window, for a deliberate
            alternative view. None uses the window's own end.
        time_step: Keep every nth timepoint.

    Returns:
        The timepoints to score, ascending.

    Raises:
        ValueError: If time_step is below 1, or nothing survives.
    """
    if time_step < 1:
        raise ValueError(f"time_step must be at least 1, got {time_step}")

    end = window.end_timepoint
    if max_timepoint is not None:
        if max_timepoint < window.start_timepoint:
            raise ValueError(
                f"--max-timepoint {max_timepoint} is before the window's "
                f"start of {window.start_timepoint}"
            )
        end = min(end, max_timepoint)

    chosen = sorted(
        t for t in set(available) if window.start_timepoint <= t <= end
    )[::time_step]
    if not chosen:
        raise ValueError(
            f"No timepoints between {window.start_timepoint} and {end}. "
            "Check the window in config/analysis_window.yaml."
        )
    return chosen
