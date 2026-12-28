"""The outlier scores of a series, the highest marked."""

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from xai_epf.look import style

if TYPE_CHECKING:
    from xai_epf.outside.matplotlib import Drawing, Panel

# Where the axis of the scores goes from linear to logarithmic: most are below 10 and
# the highest reach the thousands.
_LINEAR_UP_TO = 1

# The size of the marked scores, that of a point of a layer that is not dense.
_MARK_SIZE = style.MARKER_SIZE

# The height of the figure, in mm, and how far the axis of the scores of each panel
# reaches, in times its highest score.
_HEIGHT = 91
_AXIS_TOP = 1.5


def drawing(
    name: str, days: pd.Index, by_hours: np.ndarray, by_days: np.ndarray
) -> "Drawing":
    """Return the outlier scores of a series, on its `days`.

    Those of the adjacent hours, `by_hours`, a day per line, and those of the same hour
    of the surrounding days, `by_days`, in time, with the highest of each neighbourhood
    in red.
    """
    from xai_epf.dataset.outliers import highest
    from xai_epf.dataset.parameters import DAY_HALF_WIDTH, HIGHEST, HOUR_HALF_WIDTH
    from xai_epf.days import HOURS_PER_DAY, instants
    from xai_epf.information_sets import title
    from xai_epf.look import figure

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
    """Give a panel of `scores` its vertical axis, from 0 to over the highest."""
    panel.ylimits(0, np.nanmax(scores) * _AXIS_TOP)
    panel.logarithmic(_LINEAR_UP_TO)
