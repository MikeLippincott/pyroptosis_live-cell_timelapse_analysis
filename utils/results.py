"""Write and read results files that remember their analysis window.

The window is tunable, which creates a failure mode: change it, re-run some
modules but not others, and a plot will mix results from two different
windows without saying so. Nothing in a bare parquet file records which
window produced it.

So every results file written through here carries its window, and every
results file read through here is checked against the window in force. A
mismatch is reported rather than silently plotted.

The same applies to run resolution. A smoke run at a coarse time step
writes a file that looks exactly like a full run, and a figure built from
it looks finished. The settings are stamped too, so a reader can tell the
difference.
"""

from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path
from typing import Any

import pandas as pd

from .config import AnalysisWindow, repo_root

WINDOW_COLUMNS = (
    "Meta_window_start",
    "Meta_window_end",
    "Meta_window_source",
    "Meta_written_at",
    "Meta_settings",
)


def stamp_window(
    frame: pd.DataFrame,
    window: AnalysisWindow,
    settings: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Add the analysis window and run settings to a results frame.

    Args:
        frame: The results.
        window: The window these results were computed under.
        settings: The run settings, such as the time step and how many
            permutations built the nulls. Stamped so a coarse smoke run is
            distinguishable from a full one.

    Returns:
        A copy carrying the stamp columns.
    """
    out = frame.copy()
    out["Meta_window_start"] = window.start_timepoint
    out["Meta_window_end"] = window.end_timepoint
    out["Meta_window_source"] = window.source
    out["Meta_written_at"] = _dt.datetime.now().isoformat(timespec="seconds")
    out["Meta_settings"] = json.dumps(settings or {}, sort_keys=True)
    return out


def write_results(
    frame: pd.DataFrame,
    path: Path | str,
    window: AnalysisWindow,
    settings: dict[str, Any] | None = None,
) -> Path:
    """Write a results file that remembers its window and settings.

    Args:
        frame: The results.
        path: Where to write.
        window: The window these results were computed under.
        settings: The run settings, such as the time step.

    Returns:
        The path written.
    """
    out_path = Path(path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stamp_window(frame, window, settings).to_parquet(out_path, index=False)
    return out_path


def settings_of(frame: pd.DataFrame) -> dict[str, Any]:
    """Return the run settings a results frame was computed under.

    Args:
        frame: A results frame.

    Returns:
        The settings, empty when the file predates stamping.
    """
    if "Meta_settings" not in frame.columns:
        return {}
    raw = frame["Meta_settings"].iloc[0]
    try:
        return dict(json.loads(raw))
    except (TypeError, ValueError):
        return {}


def figure_stamp(
    window: AnalysisWindow, source: Path | str, settings: dict[str, Any] | None = None
) -> dict[str, str]:
    """Build PNG metadata recording what a figure was drawn from.

    A figure carries no stamp of its own, so a plot rebuilt from coarse or
    stale results looks exactly like one rebuilt from good results. File
    modification times do not settle it either: re-running a plot script
    touches the figure without changing what it shows.

    Args:
        window: The window the underlying results were computed under.
        source: The results file the figure was drawn from.
        settings: The run settings of those results.

    Returns:
        A metadata mapping for matplotlib's savefig.
    """
    return {
        "window_start": str(window.start_timepoint),
        "window_end": str(window.end_timepoint),
        "window_source": str(window.source),
        "results_source": str(Path(source).name),
        "results_settings": json.dumps(settings or {}, sort_keys=True),
        "drawn_at": _dt.datetime.now().isoformat(timespec="seconds"),
    }


def read_figure_stamp(path: Path | str) -> dict[str, str]:
    """Read back the metadata a figure was saved with.

    Args:
        path: The PNG.

    Returns:
        The stamp, empty when the figure carries none.
    """
    from PIL import Image

    try:
        with Image.open(path) as image:
            info = dict(image.info)
    except (OSError, ValueError):
        return {}
    return {
        key: str(value)
        for key, value in info.items()
        if key
        in {
            "window_start",
            "window_end",
            "window_source",
            "results_source",
            "results_settings",
            "drawn_at",
        }
    }


def window_of(frame: pd.DataFrame) -> tuple[int, int] | None:
    """Return the window a results frame was computed under.

    Args:
        frame: A results frame.

    Returns:
        The inclusive (start, end), or None when the file predates
        stamping.
    """
    if "Meta_window_start" not in frame.columns:
        return None
    return (
        int(frame["Meta_window_start"].iloc[0]),
        int(frame["Meta_window_end"].iloc[0]),
    )


def read_results(
    path: Path | str,
    window: AnalysisWindow | None = None,
    strict: bool = False,
) -> pd.DataFrame:
    """Read a results file and check it was computed under this window.

    Args:
        path: The results file.
        window: The window in force. None skips the check.
        strict: Raise on a mismatch instead of warning.

    Returns:
        The results.

    Raises:
        FileNotFoundError: When the file does not exist.
        ValueError: On a mismatch when strict is set.
    """
    result_path = Path(path)
    if not result_path.is_file():
        raise FileNotFoundError(
            f"No results at {result_path}. Run the module that writes it "
            "before the script that reads it."
        )
    frame = pd.read_parquet(result_path)
    if window is None:
        return frame

    found = window_of(frame)
    if found is None:
        print(
            f"  NOTE: {result_path.name} predates window stamping, so it "
            "cannot be checked against the current window. Re-run the "
            "module that writes it to remove this note."
        )
        return frame

    wanted = (window.start_timepoint, window.end_timepoint)
    if found != wanted:
        message = (
            f"{result_path.name} was computed under timepoints "
            f"{found[0]}-{found[1]}, but the window in force is "
            f"{wanted[0]}-{wanted[1]}. Re-run the module that writes it, "
            "or these results do not describe the current window."
        )
        if strict:
            raise ValueError(message)
        print(f"  WARNING: {message}")

    settings = settings_of(frame)
    if settings:
        shown = ", ".join(f"{k}={v}" for k, v in sorted(settings.items()))
        print(f"  {result_path.name} was written with {shown}")
    return frame


def resolve_output(override: str | None, default_path: Path) -> Path:
    """Return --output when given, else the canonical path.

    Args:
        override: The --output value, or None.
        default_path: Where the script normally writes.

    Returns:
        The path to write.

    Scripts here always wrote one fixed path, so an exploratory run at
    smoke settings destroyed the published result. That happened twice in
    one session, both times while verifying something unrelated, and both
    times the audit reported it only afterwards.
    """
    return Path(override) if override else Path(default_path)

def describe_path(path) -> str:
    """A repo-relative path when possible, the full path otherwise.

    relative_to raises when the path is outside the repository, which is
    exactly where --output sends it, so printing a written file used to
    crash the run AFTER the write had succeeded.
    """
    from pathlib import Path as _Path

    path = _Path(path)
    for base in (_Path.cwd(), repo_root()):
        try:
            return str(path.relative_to(base))
        except ValueError:
            continue
    return str(path)


def write_json_results(
    payload: dict,
    out_path: Path,
    window: AnalysisWindow,
    settings: dict | None = None,
) -> Path:
    """Write a JSON results file that remembers its window and settings.

    Args:
        payload: The results themselves.
        out_path: Where to write.
        window: The analysis window the run used.
        settings: The run settings, such as the time step.

    Returns:
        The path written.

    The two most-quoted result sets in this repository, module 4's
    headline accuracies and module 1's photobleaching fits, were JSON with
    no record of the window they ran under, while twelve less important
    parquet files carried a full stamp and were audited every run. A
    reader had no way to tell whether the headline described the window in
    force.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stamped = {
        "_meta": {
            "window_start": int(window.start_timepoint),
            "window_end": int(window.end_timepoint),
            "window_source": window.source,
            "written_at": _dt.datetime.now().replace(microsecond=0).isoformat(),
            "settings": settings or {},
        },
        **payload,
    }
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(stamped, handle, indent=2)
    return out_path


def json_window(path: Path) -> tuple[int, int] | None:
    """Return the window a JSON results file records, or None.

    Args:
        path: The JSON file.

    Returns:
        (start, end), or None when the file carries no stamp.
    """
    try:
        with Path(path).open(encoding="utf-8") as handle:
            meta = json.load(handle).get("_meta")
    except (OSError, ValueError):
        return None
    if not isinstance(meta, dict):
        return None
    start, end = meta.get("window_start"), meta.get("window_end")
    if start is None or end is None:
        return None
    return int(start), int(end)


def read_json_results(path: Path, window: AnalysisWindow | None = None) -> dict:
    """Read a stamped JSON results file, without its stamp.

    Args:
        path: The JSON file.
        window: When given, warn if the file describes another window.

    Returns:
        The payload, with the _meta block removed.

    Consumers iterate the top-level keys of these files, so handing them
    the stamp breaks them: adding _meta to death_mode_results.json made
    plot_death_mode read it as a feature set and raise KeyError on
    balanced_accuracy. This strips it, the way read_results drops the
    Meta_ columns from a parquet.
    """
    with Path(path).open(encoding="utf-8") as handle:
        payload = json.load(handle)

    meta = payload.pop("_meta", None)
    if window is not None and isinstance(meta, dict):
        start, end = meta.get("window_start"), meta.get("window_end")
        if start is not None and end is not None:
            found = (int(start), int(end))
            wanted = (window.start_timepoint, window.end_timepoint)
            if found != wanted:
                print(
                    f"  WARNING: {Path(path).name} was computed over "
                    f"timepoints {found[0]}-{found[1]}, but "
                    f"{wanted[0]}-{wanted[1]} is in force."
                )
    return payload
