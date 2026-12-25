"""The figure of a series of the dataset: each of its hourly values, in a line."""

import pandas as pd

from xai_epf.door import Door

# The height of the figure, in mm.
_HEIGHT = 46


def draw(door: Door, name: str, frame: pd.DataFrame) -> None:
    """Draw each hourly value of a series, `frame` in days by hours.

    The figure goes to the folder of the series, `<series>.svg`, and an absent hour,
    like those of the blackout, cuts the line there instead of joining its neighbours.
    """
    from xai_epf.build import hourly_rows
    from xai_epf.build.title import title
    from xai_epf.shared import paths
    from xai_epf.shared.information_sets import information
    from xai_epf.shared.look import figure, unit_label

    instants = hourly_rows.instants(frame.index)
    drawing = figure.canvas(1, 1, _HEIGHT, shared_y=False)
    (panel,) = drawing.panels
    values = frame.to_numpy().ravel()
    figure.draw_line(panel, instants, values, figure.OTHER_COLOUR)

    unit = information.kind_of(name).unit
    panel.title(f"{title(name)}, de {frame.index[0].year} a {frame.index[-1].year}")
    panel.ylabel(unit_label.unit_label("valor horari", unit))
    panel.xlimits(instants[0], instants[-1])
    figure.save(door, drawing, paths.DATA_FIGURES / name, name)
