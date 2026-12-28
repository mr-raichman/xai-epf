"""A series over time, each hourly value in a line."""

from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from xai_epf.outside.matplotlib import Drawing

# The height of the figure, in mm.
_HEIGHT = 46


def drawing(name: str, frame: pd.DataFrame) -> "Drawing":
    """Return each hourly value of a series, `frame` in days by hours.

    An absent hour, like those of the blackout, cuts the line there instead of joining
    its neighbours.
    """
    from xai_epf.days import instants
    from xai_epf.information_sets import kind_of, title
    from xai_epf.look import figure, style

    times = instants(frame.index)
    drawing = figure.canvas(1, 1, _HEIGHT, shared_y=False)
    (panel,) = drawing.panels
    values = frame.to_numpy().ravel()
    figure.draw_line(panel, times, values, style.OTHER_COLOUR)

    unit = kind_of(name).unit
    panel.title(f"{title(name)}, de {frame.index[0].year} a {frame.index[-1].year}")
    panel.ylabel(figure.unit_label("valor horari", unit))
    panel.xlimits(times[0], times[-1])
    return drawing
