"""The autocorrelation of each family's errors, with its Ljung-Box test."""

from typing import TYPE_CHECKING

import pandas as pd

from xai_epf.look.style import Colour

if TYPE_CHECKING:
    from xai_epf.outside.matplotlib import Drawing, Panel

# Where 95 % of the autocorrelations of a white noise fall: within ±1.96/√T, with T the
# length of the series, here the days with an error (Hyndman and Athanasopoulos, 2021).
_WHITE_NOISE_Z = 1.96

_PER_ROW = 3
# The height of a panel over its width.
_ASPECT = 3 / 4

# The smallest p-value written; a smaller one is told as under it.
_SMALLEST_P = 0.001


def drawing(
    secondary: pd.DataFrame, tested: list[str], gap: int, colours: dict[str, Colour]
) -> "Drawing":
    """Return a panel per family with the test, `tested`.

    `gap` is the days left out of the training beside each held-out week.
    """
    from xai_epf.look import figure
    from xai_epf.units import UNITLESS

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
    """Draw the autocorrelations of the errors of a family, all the seeds stitched.

    With the lags of `gap` and of the week marked, and the band where 95 % of them would
    fall if the error were white noise.
    """
    import numpy as np

    from xai_epf.days import DAYS_PER_WEEK
    from xai_epf.look import style
    from xai_epf.passes.figures.labels import FAMILY_LABELS
    from xai_epf.passes.measures import table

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
    for lag in (gap, DAYS_PER_WEEK):
        panel.vertical(lag, **style.GUIDE_LINE)
    panel.horizontal(0, **style.GUIDE_LINE)
    panel.title(f"{FAMILY_LABELS[family]}\n{_p_value(p)}")


def _p_value(value: float) -> str:
    """Return `p = 0,03`, or `p < 0,001` of one below the smallest."""
    from xai_epf.look.digits import catalan

    if value < _SMALLEST_P:
        return f"p < {catalan(str(_SMALLEST_P))}"
    return f"p = {catalan(f'{value:.2g}')}"
