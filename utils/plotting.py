"""Shared plotting helpers.

The point of this module is that a figure should state its units. Every
plot in this repository used frame numbers on the x axis while the imaging
interval was unknown, which was honest but unreadable: a reader cannot tell
whether timepoint 89 is an hour or a day into the experiment. The interval
is now confirmed at 10 minutes from the acquisition protocol, so the axes
can carry hours as well, and this is the one place that decision lives.
"""

from __future__ import annotations

from typing import Any

__all__ = ["label_time_axis"]


def label_time_axis(
    axis: Any, config: Any, *, label: bool = True, hours: bool = True
) -> bool:
    """Label a time axis, adding an hours scale when the interval is known.

    Args:
        axis: The matplotlib axis whose x axis counts timepoints.
        config: A loaded Config, which knows the interval.
        label: Whether to set the x label. Pass False for a stacked panel
            whose label belongs on the panel below it.
        hours: Whether to add the hours scale. Pass False on every panel
            but the top one of a stacked figure: a second hours axis
            halfway down reads as if it belonged to the panel above it,
            which is worse than not having it.

    Returns:
        True when an hours scale was added, False when the interval is not
        confirmed and the axis is left in frame numbers.

    The hours scale is added ONLY when config reports a confirmed interval.
    An unconfirmed guess must never reach a figure, because a reader has no
    way to tell a labelled axis from an assumed one.
    """
    minutes = config.minutes_per_timepoint
    if minutes is None:
        if label:
            axis.set_xlabel("timepoint")
        return False

    if label:
        axis.set_xlabel(f"timepoint ({minutes:g} min apart)")
    if not hours:
        return False
    secondary = axis.secondary_xaxis(
        "top",
        functions=(lambda t: t * minutes / 60.0, lambda h: h * 60.0 / minutes),
    )
    secondary.set_xlabel("hours")
    return True
