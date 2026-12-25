"""The correlogram of the errors of each family of a pass, from the Ljung-Box test."""

from typing import TYPE_CHECKING, Any

import pandas as pd

from xai_epf.shared.colour import Colour
from xai_epf.shared.look import figure

if TYPE_CHECKING:
    from xai_epf.outside.matplotlib import Drawing, Panel

# Where 95 % of the autocorrelations of a white noise fall: within ±1.96/√T, with T the
# length of the series, here the days with an error (Hyndman and Athanasopoulos, 2021).
_WHITE_NOISE_Z = 1.96

# Columns of the figure, one family per panel, and the height of each panel over its
# width.
_AUTOCORRELATION_PER_ROW = 3
_AUTOCORRELATION_ASPECT = 3 / 4


def correlograms(
    records: dict[str, dict[str, Any]],
    secondary: pd.DataFrame,
    complete: list[str],
    colours: dict[str, Colour],
) -> "Drawing | None":
    """Return the correlogram of the errors of each family of a pass with the test.

    From the numbers of `part_i_secondary.csv`, `secondary`, of the complete families,
    `complete`, and the `records` of all: of each family, the autocorrelations of the
    series stitched from all the seeds, its p-value and its days, of its colour from
    `colours`; it marks the distance of the partition and the week, and where 95 % of
    the autocorrelations would fall if the error were white noise. `None` if no family
    has the test.
    """
    from xai_epf.shared.figures import measure_rows
    from xai_epf.shared.look.figure_labels import FAMILY_LABELS
    from xai_epf.shared.units import UNITLESS

    checked = measure_rows.having(secondary, "ljung_box_q", complete, seed=None)
    if not checked:
        return None
    # The same for each family of a pass, that of its information set.
    gap = records[checked[0]]["gap"]
    drawing = figure.panel_grid(
        len(checked),
        _AUTOCORRELATION_PER_ROW,
        _AUTOCORRELATION_ASPECT,
        shared_x=False,
        shared_y=True,
    )
    for panel, family in zip(drawing.panels, checked, strict=False):
        shown = _correlogram(panel, secondary, family, gap, colours[family])
        panel.title(f"{FAMILY_LABELS[family]}\n{shown}")
    figure.label_once(drawing, ("retard", "dies"), ("autocorrelació", UNITLESS))
    return drawing


def _correlogram(
    panel: "Panel", secondary: pd.DataFrame, family: str, gap: int, colour: Colour
) -> str:
    """Draw the autocorrelations of a family, of `colour`, and return its p-value.

    `gap` is the days between the parts of the partition. The p-value is written as a
    figure does.
    """
    import numpy as np

    from xai_epf.shared.calendar.days_per_week import DAYS_PER_WEEK
    from xai_epf.shared.figures import measure_rows
    from xai_epf.shared.figures.ljung_box import p_value

    lags = measure_rows.rows(secondary, "autocorrelation", family, seed=None)
    value, days = (
        measure_rows.number(secondary, f"ljung_box_{kind}", family, seed=None)
        for kind in ("p", "days")
    )
    panel.bars(
        lags["subject"].astype(int),
        lags["value"],
        colour=colour,
        width=figure.BAR_WIDTH,
    )
    bound = _WHITE_NOISE_Z / np.sqrt(days)
    panel.band(
        -bound,
        bound,
        colour=figure.REFERENCE_COLOUR,
        opacity=figure.BAND_OPACITY,
        bordered=False,
    )
    for lag in (gap, DAYS_PER_WEEK):
        panel.vertical(lag, **figure.REFERENCE_LINE)
    panel.horizontal(0, **figure.REFERENCE_LINE)
    return p_value.p_value(value)
