"""The autocorrelation of each family's errors, with its Ljung-Box test."""

from typing import TYPE_CHECKING

import pandas as pd

from xai_epf.figures.look.style import Colour

if TYPE_CHECKING:
    from xai_epf.outside.matplotlib import Drawing, Panel

# Where 95 % of the autocorrelations of a white noise fall: within ±1.96/√T, with T the
# length of the series, here the days with an error (Hyndman and Athanasopoulos, 2021).
_WHITE_NOISE_Z = 1.96

_PER_ROW = 3
# The height of a panel over its width.
_ASPECT = 3 / 4

_SMALLEST_P = 0.001


def drawing(
    secondary: pd.DataFrame, tested: list[str], gap: int, colours: dict[str, Colour]
) -> "Drawing":
    from xai_epf.figures.look import figure
    from xai_epf.inputs.units import UNITLESS

    drawing = figure.panel_grid(
        len(tested), _PER_ROW, _ASPECT, shared_x=False, shared_y=True
    )
    for panel, family in zip(drawing.panels, tested, strict=False):
        _correlogram(panel, secondary, family, gap, colours[family])
    figure.label_once(drawing, ("retard", "dies"), ("autocorrelació", UNITLESS))
    return drawing


def _correlogram(
    panel: "Panel", secondary: pd.DataFrame, family: str, gap: int, colour: Colour
) -> None:
    import numpy as np

    from xai_epf.figures.labels import FAMILY_LABELS
    from xai_epf.figures.look import style
    from xai_epf.inputs.days import DAYS_PER_WEEK
    from xai_epf.measures import table

    lags = table.rows(secondary, "autocorrelation", family, seed=None)
    p, days = (
        table.number(secondary, f"ljung_box_{kind}", family, seed=None)
        for kind in ("p", "days")
    )
    panel.bars(
        lags["subject"].astype(int),
        lags["value"],
        colour=colour,
        width=style.BAR_WIDTH,
    )
    bound = _WHITE_NOISE_Z / np.sqrt(days)
    panel.band(
        -bound,
        bound,
        colour=style.GUIDE_COLOUR,
        opacity=style.BAND_OPACITY,
        bordered=False,
    )
    # The days left out of the training beside each held-out week, and the week.
    for lag in (gap, DAYS_PER_WEEK):
        panel.vertical(lag, **style.GUIDE_LINE)
    panel.horizontal(0, **style.GUIDE_LINE)
    panel.title(f"{FAMILY_LABELS[family]}\n{_p_value(p)}")


def _p_value(value: float) -> str:
    from xai_epf.figures.look.digits import catalan

    if value < _SMALLEST_P:
        return f"p < {catalan(str(_SMALLEST_P))}"
    return f"p = {catalan(f'{value:.2g}')}"
