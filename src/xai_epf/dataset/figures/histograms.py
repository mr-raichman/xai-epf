"""How the values of a series are spread: those of every hour, and of one."""

from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from xai_epf.outside.matplotlib import Drawing

# The bins of each histogram; the hour, counted from 0, that has one of its own, the one
# that starts at 12:00; and the height of each panel divided by its width.
_BINS = 80
_HOUR = 12
_ASPECT = 0.3


def drawing(name: str, frame: pd.DataFrame) -> "Drawing":
    """Return the histogram of the values of a series, of all the hours and of 12:00.

    `frame` is the series in days by hours, all its stretch. Two panels that share the
    axis of the values; an absent hour, like those of the blackout, does not count in
    it.
    """
    import numpy as np

    from xai_epf.information_sets import kind_of
    from xai_epf.look import figure, style
    from xai_epf.units import UNITLESS

    shown = (
        ("totes les hores", frame.to_numpy().ravel()),
        (f"hora {_HOUR + 1}", frame.iloc[:, _HOUR].to_numpy()),
    )
    drawing = figure.panel_grid(len(shown), 1, _ASPECT, shared_x=True, shared_y=False)
    for panel, (title, values) in zip(drawing.panels, shown, strict=True):
        panel.histogram(
            values[~np.isnan(values)], bins=_BINS, colour=style.OTHER_COLOUR
        )
        panel.title(title)
    unit = kind_of(name).unit
    figure.label_once(drawing, ("valor horari", unit), ("hores", UNITLESS))
    return drawing
