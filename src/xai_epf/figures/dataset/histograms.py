"""How the values of a series are spread: those of every hour, and of one."""

from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from xai_epf.outside.matplotlib import Drawing

_BINS = 80
# Counted from 0: the one that starts at 12:00.
_HOUR = 12
# The height of each panel over its width.
_ASPECT = 0.3


def drawing(name: str, frame: pd.DataFrame) -> "Drawing":
    import numpy as np

    from xai_epf.figures.look import figure, style
    from xai_epf.inputs.information_sets import kind_of
    from xai_epf.inputs.units import UNITLESS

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
