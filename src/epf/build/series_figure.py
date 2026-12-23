"""The figure of a series of the dataset: each of its hourly values, in a line."""

# L'alçada de la figura, en mm.
_HEIGHT = 46


def draw(name, frame):
    """Dibuixa cada valor horari d'una sèrie, `frame` en dies per hores.

    La figura va a la carpeta de la sèrie, `<sèrie>.svg`, i una hora absent, com les de
    l'apagada, hi talla la línia en lloc d'unir-ne les veïnes.
    """
    import numpy as np
    import pandas as pd

    from epf.shared.look import figure, unit_label
    from epf.shared.information_sets import information
    from epf.shared import paths
    from epf.build.title import title
    from epf.shared.calendar.hours_per_day import HOURS_PER_DAY

    instants = frame.index.repeat(HOURS_PER_DAY) + pd.to_timedelta(
        np.tile(np.arange(HOURS_PER_DAY), len(frame)), unit="h"
    )

    drawing = figure.canvas(1, 1, _HEIGHT)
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
