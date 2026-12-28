"""The R², the MAE and the rMAE of each family on the test, a panel each."""

from typing import TYPE_CHECKING, NamedTuple

import pandas as pd

from xai_epf.look import style
from xai_epf.look.style import Colour
from xai_epf.passes.measures import table
from xai_epf.units import PRICE_UNITS, UNITLESS

if TYPE_CHECKING:
    from xai_epf.outside.matplotlib import Drawing, Panel


class _Metric(NamedTuple):
    """A metric, by the name of its measure.

    `guided` where 1 is the copy that divides it, which a line marks.
    """

    measure: str
    title: str
    unit: str
    guided: bool


# By their symbols: three long titles do not fit side by side.
_METRICS = (
    _Metric("r2", "R²", UNITLESS, guided=False),
    _Metric("mae", "MAE", PRICE_UNITS, guided=False),
    _Metric("rmae", "rMAE", UNITLESS, guided=True),
)


def drawing(
    main: pd.DataFrame, complete: list[str], colours: dict[str, Colour]
) -> "Drawing":
    """Return the main metrics of the families, a row each, the first at the top.

    A pass without the copy that divides the rMAE has no panel of it.
    """
    from xai_epf.look import figure
    from xai_epf.passes.figures.labels import of_families

    metrics = [one for one in _METRICS if table.having(main, one.measure, complete)]
    drawing = figure.canvas(
        1, len(metrics), figure.rows_height(len(complete)), shared_y=True
    )
    positions = range(len(complete))[::-1]
    placed = list(zip(positions, complete, strict=True))
    for panel, metric in zip(drawing.panels, metrics, strict=True):
        _scores(panel, main, metric.measure, placed, colours)
        if metric.guided:
            panel.vertical(1, **style.GUIDE_LINE)
        panel.xlabel(figure.unit_label(metric.title, metric.unit))
    drawing.panels[0].yticks(positions, of_families(complete))
    return drawing


def _scores(
    panel: "Panel",
    main: pd.DataFrame,
    measure: str,
    placed: list[tuple[int, str]],
    colours: dict[str, Colour],
) -> None:
    """Draw a metric of each family of `placed`, with its position.

    The best configuration of each seed with a marker of the family's colour, and the
    others with a small and transparent one behind.
    """
    for position, family in placed:
        best = table.rows(main, measure, family, rank=0)
        found = table.rows(main, measure, family)
        others = found[found["rank"] > 0]
        panel.dots(
            others["value"],
            [position] * len(others),
            colour=colours[family],
            size=style.MARKER_SIZE / 2,
            opacity=style.POINT_OPACITY,
        )
        panel.dots(
            best["value"],
            [position] * len(best),
            colour=colours[family],
            size=style.MARKER_SIZE,
            opacity=1,
        )
