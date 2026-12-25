"""The elastic net's fit of a configuration with its attribution, hour by hour.

The one of Uniejewski et al. (2016).
"""

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from xai_epf.run.linear_attribution import LinearAttribution
from xai_epf.run.shared.fitted_model import Fitted


def fitted(
    X: pd.DataFrame,
    y: pd.Series,
    training_days: pd.DatetimeIndex,
    test_days: pd.DatetimeIndex,
    explained: pd.DatetimeIndex,
    numbers: dict[str, Any],
    series: dict[str, list[int]],
) -> tuple[Fitted, str]:
    """Fit the 24 models of a configuration and explain its explained rows.

    The penalty and the mixing are those of `numbers`, and the groups of the columns,
    those of `series`, those of the information set with their lags. It also returns how
    the models stopped, in a line.
    """
    from xai_epf.run import regression
    from xai_epf.run.shared.additivity.additivity_tolerance import TRANSFORMED_TOLERANCE
    from xai_epf.run.shared.additivity.explanation_sum import strayed

    training, test, shown = (
        X.index.isin(days) for days in (training_days, test_days, explained)
    )
    model: regression.Hours = regression.fit_rows(
        X[training], y[training], numbers["penalty"], numbers["mixing"]
    )
    attributed = regression.attribute_rows(model, X[shown])
    iterations = regression.iterations(model)
    saved = _saved(X[shown], attributed, series)
    found = Fitted(
        regression.predict_rows(model, X[test]).to_numpy(),
        y[test].to_numpy(),
        saved | {"iterations": np.array(iterations)},
        strayed(attributed.base, attributed.values, 1, attributed.transformed),
        TRANSFORMED_TOLERANCE,
        stored=_sums,
    )
    return found, _said(iterations)


def _saved(
    X: pd.DataFrame, attributed: LinearAttribution, series: dict[str, list[int]]
) -> dict[str, ArrayLike]:
    """Return what a fitted model saves of the attribution of the explained rows."""
    from xai_epf.shared.groups.column_group import groups
    from xai_epf.shared.units import TRANSFORMED_UNITS

    columns = attributed.values.columns
    return {
        "columns": np.array(columns, dtype=str),
        "groups": groups(columns, series),
        "inputs": X[columns].to_numpy(),
        "unit": TRANSFORMED_UNITS,
        "values": attributed.values.to_numpy(),
        "base": attributed.base.to_numpy(),
        "transformed": attributed.transformed.to_numpy(),
    }


def _said(iterations: list[int]) -> str:
    """Return how the models of the hours stopped, in a line."""
    from xai_epf.run.shared.stop_reasons import STOPPED
    from xai_epf.shared.counted import counted

    why, most = _stopped(iterations)
    made = counted(most, "iteration", "iterations")
    return f"at most {made} in one of the hours; {STOPPED[why]}"


def _sums(
    found: Mapping[str, np.ndarray],
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return the elastic net's sum on its file, in the transformed space."""
    from xai_epf.run.shared.additivity.explanation_sum import summed

    return [(*summed(found["base"], found["values"], 1), found["transformed"])]


def _stopped(iterations: list[int]) -> tuple[str, int]:
    """Return why the models of the hours stop, and the iterations of the longest.

    `iterations` are those of each hour. By `"ceiling"`, `MAX_ITER`, if some hour
    reaches it, and if not by `"tolerance"`, that of the coordinate descent.
    """
    from xai_epf.run.hyperparameters import MAX_ITER

    most = max(iterations)
    return ("ceiling" if most >= MAX_ITER else "tolerance"), most
