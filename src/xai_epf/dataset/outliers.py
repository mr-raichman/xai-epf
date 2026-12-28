"""How far each value of a series lies from its neighbours.

It refuses nothing, and carries no threshold.
"""

import numpy as np
import pandas as pd

from xai_epf.door import Door


def report(door: Door, name: str, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Score each value of a series against its neighbours and save the highest.

    Of each neighbourhood, the adjacent hours of the chronological series, `hours`, and
    the same hour of the surrounding days, `days`, it saves the highest scores in
    `outliers_<series>.csv`, in the folder of the series, each with the value and the
    median and the MAD of its window. It returns all the scores of each neighbourhood,
    in days by hours.
    """
    from xai_epf import paths
    from xai_epf.dataset.parameters import DAY_HALF_WIDTH, HOUR_HALF_WIDTH
    from xai_epf.dataset.stored import written_hours

    values = frame.to_numpy().ravel()
    same_hour = [
        _window_median_mad(frame[column].to_numpy(), DAY_HALF_WIDTH)
        for column in frame.columns
    ]
    windows = {
        "hours": _window_median_mad(values, HOUR_HALF_WIDTH),
        "days": (
            np.column_stack([median for median, _ in same_hour]).ravel(),
            np.column_stack([mad for _, mad in same_hour]).ravel(),
        ),
    }
    scores = {
        view: _hampel_score(values, median, mad)
        for view, (median, mad) in windows.items()
    }
    days, hours = written_hours(frame.index)
    rows = []
    for view, (median, mad) in windows.items():
        marks = highest(scores[view])
        marks = marks[np.argsort(-scores[view][marks], kind="stable")]
        rows.append(
            pd.DataFrame(
                {
                    "neighbourhood": view,
                    "day": days[marks],
                    "hour": hours[marks],
                    "value": values[marks],
                    "median": median[marks],
                    "mad": mad[marks],
                    "score": scores[view][marks],
                }
            )
        )
    door.write(
        paths.series_figures(name) / f"outliers_{name}.csv",
        pd.concat(rows).to_csv(index=False, lineterminator="\n").encode(),
    )
    return scores["hours"].reshape(frame.shape), scores["days"].reshape(frame.shape)


def highest(scores: np.ndarray) -> np.ndarray:
    """Return the positions of the highest scores that are kept, without the NaN.

    They are positions of `scores` flattened, from the lowest score to the highest.
    """
    from xai_epf.dataset.parameters import HIGHEST

    flat = scores.ravel()
    kept = np.argsort(np.nan_to_num(flat, nan=-np.inf))[-HIGHEST:]
    return kept[~np.isnan(flat[kept])]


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


def _hampel_score(
    values: np.ndarray, median: np.ndarray, mad: np.ndarray
) -> np.ndarray:
    """Return the distance of each value to the median of its window, in MADs.

    A window of zero MAD scores 0, and the ends without a complete window, NaN.
    """
    distance = np.abs(np.asarray(values, dtype=float) - median)
    score = np.divide(distance, mad, out=np.zeros_like(distance), where=mad > 0)
    score[np.isnan(median)] = np.nan
    return score
