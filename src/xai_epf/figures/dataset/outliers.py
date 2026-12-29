"""The outlier scores of a series, the highest marked."""

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from xai_epf.figures.look import style

if TYPE_CHECKING:
    from xai_epf.outside.matplotlib import Drawing, Panel

# Where the axis of the scores goes from linear to logarithmic: most are below 10 and
# the highest reach the thousands.
_LINEAR_UP_TO = 1

_MARK_SIZE = style.MARKER_SIZE

# In mm.
_HEIGHT = 91
# In times the highest score of the panel.
_AXIS_TOP = 1.5


def drawing(
    name: str, days: pd.Index, by_hours: np.ndarray, by_days: np.ndarray
) -> "Drawing":
    from xai_epf.dataset.outliers import highest
    from xai_epf.dataset.parameters import DAY_HALF_WIDTH, HIGHEST, HOUR_HALF_WIDTH
    from xai_epf.figures.look import figure
    from xai_epf.inputs.days import HOURS_PER_DAY, instants
    from xai_epf.inputs.information_sets import title

    drawing = figure.canvas(2, 1, _HEIGHT, shared_y=False)
    top, bottom = drawing.panels

    hours = np.arange(HOURS_PER_DAY)
    figure.draw_strokes(
        top,
        [np.column_stack([hours, day]) for day in by_hours],
        style.OTHER_COLOUR,
    )
    marks = highest(by_hours)
    _mark(top, marks % HOURS_PER_DAY, by_hours.ravel()[marks])
    top.xlimits(0, HOURS_PER_DAY - 1)
    # The hours from 1 to 24, as OMIE numbers them.
    top.xticks(hours, [str(hour + 1) for hour in hours])
    top.xlabel("hora del dia")
    _scale(top, by_hours)
    top.title(
        f"Respecte de les hores adjacents (±{HOUR_HALF_WIDTH} h), un dia per línia, "
        f"en vermell les {HIGHEST} més altes"
    )

    times = instants(days)
    figure.draw_points(bottom, times, by_days.ravel(), style.OTHER_COLOUR)
    marks = highest(by_days)
    _mark(bottom, times[marks], by_days.ravel()[marks])
    bottom.xlimits(times[0], times[-1])
    _scale(bottom, by_days)
    bottom.title(
        f"Respecte de la mateixa hora dels dies del voltant (±{DAY_HALF_WIDTH} "
        f"dies), en vermell les {HIGHEST} més altes"
    )

    drawing.title(
        f"{title(name)}\ndistància de cada valor horari als seus veïns, de "
        f"{days[0].year} a {days[-1].year}"
    )
    drawing.ylabel(
        figure.unit_label("distància a la mediana", "MAD"), style.AXIS_TEXT_SIZE
    )
    return drawing


def _mark(panel: "Panel", x: np.ndarray | pd.DatetimeIndex, scores: np.ndarray) -> None:
    panel.points(
        x,
        scores,
        size=_MARK_SIZE,
        colour=style.MARK_COLOUR,
        bordered=True,
        on_top=True,
    )


def _scale(panel: "Panel", scores: np.ndarray) -> None:
    panel.ylimits(0, np.nanmax(scores) * _AXIS_TOP)
    panel.logarithmic(_LINEAR_UP_TO)
