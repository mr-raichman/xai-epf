"""The figure of a series of the dataset: each of its hourly values, in a line."""

# The height of the figure, in mm.
_HEIGHT = 46


def draw(name, frame):
    """Draw each hourly value of a series, `frame` in days by hours.

    The figure goes to the folder of the series, `<series>.svg`, and an absent hour,
    like those of the blackout, cuts the line there instead of joining its neighbours.
    """
    import numpy as np
    import pandas as pd

    from epf.build.title import title
    from epf.shared import paths
    from epf.shared.calendar.hours_per_day import HOURS_PER_DAY
    from epf.shared.information_sets import information
    from epf.shared.look import figure, unit_label

    instants = frame.index.repeat(HOURS_PER_DAY) + pd.to_timedelta(
        np.tile(np.arange(HOURS_PER_DAY), len(frame)), unit="h"
    )

    drawing = figure.canvas(1, 1, _HEIGHT, shared_y=False)
    (panel,) = drawing.panels
    values = frame.to_numpy().ravel()
    panel.line(
        instants,
        values,
        colour=figure.OTHER_COLOUR,
        **figure.line_style(values.size, overlapping=False),
    )

    unit = information.KINDS[information.SERIES[name].kind].unit
    panel.title(f"{title(name)}, de {frame.index[0].year} a {frame.index[-1].year}")
    panel.ylabel(unit_label.unit_label("valor horari", unit))
    panel.xlimits(instants[0], instants[-1])
    figure.save(drawing, paths.DATA_FIGURES / name, name)
