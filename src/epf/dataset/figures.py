"""Les figures de cada sèrie del dataset: cada valor horari i els seus histogrames."""

import numpy as np

from epf import information, paths
from epf.contract import figure

# L'alçada de la figura, en mm.
_HEIGHT = 46

# Les caselles de cada histograma; l'hora, comptada des de 0, que en té un de sol, la
# que comença a les 12:00; i l'alçada de cada panell entre la seva amplada.
_HISTOGRAM_BINS = 80
_HISTOGRAM_HOUR = 12
_HISTOGRAM_ASPECT = 0.3


def title(name):
    """Torna com es diu una sèrie a les figures del dataset.

    Com a les dels models, amb la primera lletra en majúscula.
    """
    label = information.SERIES[name].label
    return label[0].upper() + label[1:]


def draw(name, frame):
    """Dibuixa cada valor horari d'una sèrie, `frame` en dies per hores.

    La figura va a la carpeta de la sèrie, `<sèrie>.svg`, i una hora absent, com les de
    l'apagada, hi talla la línia en lloc d'unir-ne les veïnes.
    """
    import pandas as pd

    from epf.parameters import HOURS_PER_DAY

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
    panel.ylabel(figure.unit_label("valor horari", unit))
    panel.xlimits(instants[0], instants[-1])
    figure.save(drawing, paths.DATA_FIGURES / name, name)


def histograms(name, frame):
    """Dibuixa l'histograma dels valors d'una sèrie, de totes les hores i de les 12:00.

    `frame` és la sèrie en dies per hores, tot el seu tram. Dos panells que comparteixen
    l'eix dels valors, a `histograms_<sèrie>.svg`, a la carpeta de la sèrie; una hora
    absent, com les de l'apagada, no hi compta.
    """
    shown = (
        ("totes les hores", frame.to_numpy().ravel()),
        (f"hora {_HISTOGRAM_HOUR + 1}", frame.iloc[:, _HISTOGRAM_HOUR].to_numpy()),
    )
    drawing = figure.panel_grid(len(shown), 1, _HISTOGRAM_ASPECT, shared_x=True)
    for panel, (heading, values) in zip(drawing.panels, shown, strict=True):
        panel.histogram(
            values[~np.isnan(values)], bins=_HISTOGRAM_BINS, colour=figure.OTHER_COLOUR
        )
        panel.title(heading)
    unit = information.KINDS[information.SERIES[name].kind].unit
    figure.label_once(drawing, figure.unit_label("valor horari", unit), "hores")
    figure.save(drawing, paths.DATA_FIGURES / name, f"histograms_{name}")
