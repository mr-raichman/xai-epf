"""The histograms of a series of the dataset: its values of every hour, and of one."""

import pandas as pd

from xai_epf.door import Door

# The bins of each histogram; the hour, counted from 0, that has one of its own, the one
# that starts at 12:00; and the height of each panel divided by its width.
_HISTOGRAM_BINS = 80
_HISTOGRAM_HOUR = 12
_HISTOGRAM_ASPECT = 0.3


def histograms(door: Door, name: str, frame: pd.DataFrame) -> None:
    """Draw the histogram of the values of a series, of all the hours and of 12:00.

    `frame` is the series in days by hours, all its stretch. Two panels that share the
    axis of the values, in `histograms_<series>.svg`, in the folder of the series; an
    absent hour, like those of the blackout, does not count in it.
    """
    import numpy as np

    from xai_epf.shared import paths
    from xai_epf.shared.information_sets import information
    from xai_epf.shared.look import figure
    from xai_epf.shared.units import UNITLESS

    shown = (
        ("totes les hores", frame.to_numpy().ravel()),
        (f"hora {_HISTOGRAM_HOUR + 1}", frame.iloc[:, _HISTOGRAM_HOUR].to_numpy()),
    )
    drawing = figure.panel_grid(
        len(shown), 1, _HISTOGRAM_ASPECT, shared_x=True, shared_y=False
    )
    for panel, (heading, values) in zip(drawing.panels, shown, strict=True):
        panel.histogram(
            values[~np.isnan(values)], bins=_HISTOGRAM_BINS, colour=figure.OTHER_COLOUR
        )
        panel.title(heading)
    unit = information.kind_of(name).unit
    figure.label_once(drawing, ("valor horari", unit), ("hores", UNITLESS))
    figure.save(door, drawing, paths.DATA_FIGURES / name, f"histograms_{name}")
