"""A series over time, each hourly value in a line."""

from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from xai_epf.outside.matplotlib import Drawing

# In mm.
_HEIGHT = 46


def drawing(name: str, frame: pd.DataFrame) -> "Drawing":
    from xai_epf.figures.look import figure, style
    from xai_epf.inputs.days import instants
    from xai_epf.inputs.information_sets import kind_of, title

    times = instants(frame.index)
    drawing = figure.canvas(1, 1, _HEIGHT, shared_y=False)
    (panel,) = drawing.panels
    values = frame.to_numpy().ravel()
    # An absent hour, like the blackout's, is NaN and cuts the line there.
    figure.draw_line(panel, times, values, style.OTHER_COLOUR)

    unit = kind_of(name).unit
    panel.title(f"{title(name)}, de {frame.index[0].year} a {frame.index[-1].year}")
    panel.ylabel(figure.unit_label("valor horari", unit))
    panel.xlimits(times[0], times[-1])
    return drawing
