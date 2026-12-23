"""The figure of a series of the dataset: each of its hourly values, in a line."""

from epf.door import Door

# The height of the figure, in mm.
_HEIGHT = 46


def draw(door: Door, name, frame):
    """Draw each hourly value of a series, `frame` in days by hours.

    The figure goes to the folder of the series, `<series>.svg`, and an absent hour,
    like those of the blackout, cuts the line there instead of joining its neighbours.
    """
    from epf.build import hourly_rows
    from epf.build.title import title
    from epf.shared import paths
    from epf.shared.information_sets import information
    from epf.shared.look import figure, unit_label

    instants = hourly_rows.instants(frame.index)
    drawing = figure.canvas(1, 1, _HEIGHT, shared_y=False)
    (panel,) = drawing.panels
    values = frame.to_numpy().ravel()
    panel.line(
        instants,
        values,
        colour=figure.OTHER_COLOUR,
        **figure.line_style(values.size, overlapping=False),
    )

    unit = information.kind_of(name).unit
    panel.title(f"{title(name)}, de {frame.index[0].year} a {frame.index[-1].year}")
    panel.ylabel(unit_label.unit_label("valor horari", unit))
    panel.xlimits(instants[0], instants[-1])
    figure.save(door, drawing, paths.DATA_FIGURES / name, name)
