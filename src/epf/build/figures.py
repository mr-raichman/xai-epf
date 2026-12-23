"""The histograms of a series of the dataset: its values of every hour, and of one."""

# Les caselles de cada histograma; l'hora, comptada des de 0, que en té un de sol, la
# que comença a les 12:00; i l'alçada de cada panell entre la seva amplada.
_HISTOGRAM_BINS = 80
_HISTOGRAM_HOUR = 12
_HISTOGRAM_ASPECT = 0.3


def histograms(name, frame):
    """Dibuixa l'histograma dels valors d'una sèrie, de totes les hores i de les 12:00.

    `frame` és la sèrie en dies per hores, tot el seu tram. Dos panells que comparteixen
    l'eix dels valors, a `histograms_<sèrie>.svg`, a la carpeta de la sèrie; una hora
    absent, com les de l'apagada, no hi compta.
    """
    import numpy as np

    from epf.shared.look import figure, unit_label
    from epf.shared.information_sets import information
    from epf.shared import paths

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
    figure.label_once(drawing, unit_label.unit_label("valor horari", unit), "hores")
    figure.save(drawing, paths.DATA_FIGURES / name, f"histograms_{name}")
