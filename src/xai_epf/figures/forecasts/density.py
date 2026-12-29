"""The actual price against the forecast, by how many hours fall together."""

from typing import TYPE_CHECKING

from xai_epf.passes.fitted_model import Forecast

if TYPE_CHECKING:
    from xai_epf.outside.matplotlib import Drawing

_PER_ROW = 4
_BINS = 80


def drawing(forecasts: dict[str, dict[int, Forecast]]) -> "Drawing":
    import numpy as np

    from xai_epf.figures import labels
    from xai_epf.figures.look import figure, style
    from xai_epf.inputs.units import PRICE_UNITS

    points = {
        family: (
            np.concatenate([one.actual.ravel() for one in seeds.values()]),
            np.concatenate([one.predicted.ravel() for one in seeds.values()]),
        )
        for family, seeds in forecasts.items()
    }
    # The same bins and the same colour scale in each panel: one bar serves for all.
    every = np.concatenate([np.concatenate(found) for found in points.values()])
    edges = np.linspace(every.min(), every.max(), _BINS + 1)
    top = max(np.histogram2d(*found, bins=edges)[0].max() for found in points.values())
    drawing = figure.panel_grid(len(points), _PER_ROW, 1, shared_x=True, shared_y=True)
    for panel, family in zip(drawing.panels, points, strict=False):
        panel.density(*points[family], edges=edges, least=1, most=top)
        panel.line(edges[[0, -1]], edges[[0, -1]], **style.GUIDE_LINE)
    labels.title(drawing.panels, points)
    figure.label_once(drawing, ("preu real", PRICE_UNITS), ("previsió", PRICE_UNITS))
    figure.colorbar(drawing, panel, drawing.panels, "hores a la casella")
    return drawing
