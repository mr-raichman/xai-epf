"""The outlier study of a series: how far each value lies from its neighbours.

The report refuses nothing and carries no threshold.
"""

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from xai_epf.build import hourly_rows
from xai_epf.door import Door
from xai_epf.shared import paths
from xai_epf.shared.look import figure

if TYPE_CHECKING:
    from xai_epf.outside.matplotlib import Panel

# Neighbours of a value, on each side: the adjacent hours of the chronological series, a
# day centred on the hour, and the same hour of the surrounding days, each day of the
# week once on each side.
_HOUR_HALF_WIDTH = 12
_DAY_HALF_WIDTH = 7

# The highest scores that are saved of each neighbourhood; it is no threshold.
_HIGHEST = 100

# Where the axis of the scores goes from linear to logarithmic: most are below 10 and
# the highest reach the thousands.
_LINEAR_UP_TO = 1

# The size of the marked scores, that of a point of a layer that is not dense.
_MARK_SIZE = figure.MARKER_SIZE

# The height of the figure, in mm, and how far the axis of the scores of each panel
# reaches, in times its highest score.
_HEIGHT = 91
_AXIS_TOP = 1.5

# The name of the table and of the figure of the study of a series, without the
# extension.
_OUTLIERS = "outliers_{series}"


def _window_median_mad(
    values: np.ndarray, half_width: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the median and the MAD of the window centred on each value.

    The window has `half_width` values on each side, and the ends, without a complete
    window, are NaN.
    """
    from numpy.lib.stride_tricks import sliding_window_view

    values = np.asarray(values, dtype=float)
    windows = sliding_window_view(values, 2 * half_width + 1)
    median = np.median(windows, axis=-1)
    mad = np.median(np.abs(windows - median[:, None]), axis=-1)
    edge = np.full(half_width, np.nan)
    return np.concatenate([edge, median, edge]), np.concatenate([edge, mad, edge])


def _hampel_score(values: np.ndarray, half_width: int) -> np.ndarray:
    """Return the distance of each value to the median of its window, in MADs.

    A window of zero MAD scores 0, and the ends without a complete window, NaN.
    """
    values = np.asarray(values, dtype=float)
    median, mad = _window_median_mad(values, half_width)
    distance = np.abs(values - median)
    score = np.divide(distance, mad, out=np.zeros_like(distance), where=mad > 0)
    score[np.isnan(median)] = np.nan
    return score


def _highest(scores: np.ndarray) -> np.ndarray:
    """Return the positions of the `_HIGHEST` highest scores, without the NaN.

    They are positions of `scores` flattened, from the lowest score to the highest.
    """
    flat = np.nan_to_num(scores.ravel(), nan=-np.inf)
    return np.argsort(flat)[-_HIGHEST:]


def report(door: Door, name: str, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Score each value of a series against its neighbours and save the highest.

    Of each neighbourhood, the adjacent hours of the chronological series, `hours`, and
    the same hour of the surrounding days, `days`, it saves the `_HIGHEST` highest
    scores in `outliers_<series>.csv`, in the folder of the series, each with the value
    and the median and the MAD of its window. It returns all the scores of each
    neighbourhood, in days by hours, to draw them.
    """
    values = frame.to_numpy().ravel()
    by_hours = _hampel_score(values, _HOUR_HALF_WIDTH).reshape(frame.shape)
    by_days = np.column_stack(
        [
            _hampel_score(frame[column].to_numpy(), _DAY_HALF_WIDTH)
            for column in frame.columns
        ]
    )
    hour_median, hour_mad = _window_median_mad(values, _HOUR_HALF_WIDTH)
    day_parts = [
        _window_median_mad(frame[column].to_numpy(), _DAY_HALF_WIDTH)
        for column in frame.columns
    ]
    views = (
        ("hours", by_hours, hour_median, hour_mad),
        (
            "days",
            by_days,
            np.column_stack([part[0] for part in day_parts]).ravel(),
            np.column_stack([part[1] for part in day_parts]).ravel(),
        ),
    )
    days, hours = hourly_rows.written(frame.index)
    rows = []
    for view, scores, median, mad in views:
        marks = _highest(scores)
        marks = marks[np.argsort(-scores.ravel()[marks], kind="stable")]
        rows.append(
            pd.DataFrame(
                {
                    "neighbourhood": view,
                    "day": days[marks],
                    "hour": hours[marks],
                    "value": values[marks],
                    "median": median[marks],
                    "mad": mad[marks],
                    "score": scores.ravel()[marks],
                }
            )
        )
    door.write(
        paths.DATA_FIGURES / name / f"{_OUTLIERS.format(series=name)}.csv",
        pd.concat(rows).to_csv(index=False, lineterminator="\n").encode(),
    )
    return by_hours, by_days


def _style(panel: "Panel", title: str) -> None:
    """Give a panel the title and the vertical scale."""
    panel.title(title)
    panel.logarithmic(_LINEAR_UP_TO)


def draw(
    door: Door,
    name: str,
    title: str,
    frame: pd.DataFrame,
    by_hours: np.ndarray,
    by_days: np.ndarray,
) -> None:
    """Draw the outlier scores of a series in `outliers_<series>.svg`.

    `title` is the name of the series in the figures. In the folder of the series: those
    of the adjacent hours, `by_hours`, a day per line, and those of the same hour of the
    surrounding days, `by_days`, in time, with the `_HIGHEST` highest of each
    neighbourhood in red.
    """
    from xai_epf.shared.calendar.calendar_columns import HOUR
    from xai_epf.shared.calendar.hours_per_day import HOURS_PER_DAY
    from xai_epf.shared.look import figure_labels, unit_label

    drawing = figure.canvas(2, 1, _HEIGHT, shared_y=False)
    top, bottom = drawing.panels

    hours = np.arange(HOURS_PER_DAY)
    figure.draw_strokes(
        top,
        [np.column_stack([hours, day]) for day in by_hours],
        figure.OTHER_COLOUR,
    )
    top_marks = _highest(by_hours)
    top.points(
        top_marks % HOURS_PER_DAY,
        by_hours.ravel()[top_marks],
        size=_MARK_SIZE,
        colour=figure.MARK_COLOUR,
        bordered=True,
        on_top=True,
    )
    top.xlimits(0, HOURS_PER_DAY - 1)
    top.ylimits(0, np.nanmax(by_hours) * _AXIS_TOP)
    # The hours from 1 to 24, as OMIE numbers them.
    top.xticks(hours, [str(hour + 1) for hour in hours])
    top.xlabel(figure_labels.CALENDAR_LABELS[HOUR])
    _style(
        top,
        f"Respecte de les hores adjacents (±{_HOUR_HALF_WIDTH} h), un dia per línia, "
        f"en vermell les {_HIGHEST} més altes",
    )

    instants = hourly_rows.instants(frame.index)
    figure.draw_points(bottom, instants, by_days.ravel(), figure.OTHER_COLOUR)
    bottom_marks = _highest(by_days)
    bottom.points(
        instants[bottom_marks],
        by_days.ravel()[bottom_marks],
        size=_MARK_SIZE,
        colour=figure.MARK_COLOUR,
        bordered=True,
        on_top=True,
    )
    bottom.xlimits(instants[0], instants[-1])
    bottom.ylimits(0, np.nanmax(by_days) * _AXIS_TOP)
    _style(
        bottom,
        f"Respecte de la mateixa hora dels dies del voltant (±{_DAY_HALF_WIDTH} "
        f"dies), en vermell les {_HIGHEST} més altes",
    )

    drawing.title(
        f"{title}\ndistància de cada valor horari als seus veïns, de "
        f"{frame.index[0].year} a {frame.index[-1].year}"
    )
    drawing.ylabel(
        unit_label.unit_label("distància a la mediana", "MAD"), figure.AXIS_TEXT_SIZE
    )
    folder = paths.DATA_FIGURES / name
    figure.save(door, drawing, folder, _OUTLIERS.format(series=name))
