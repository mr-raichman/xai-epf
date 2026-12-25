"""The network's fit of a configuration with its attribution."""

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from xai_epf.run.shared.dnn import network
from xai_epf.run.shared.fitted_model import Fitted
from xai_epf.run.shared.split import Partition


def fitted(
    X: pd.DataFrame,
    y: pd.DataFrame,
    parts: Partition,
    explained: pd.DatetimeIndex,
    seed: int,
    numbers: dict[str, Any],
    series: dict[str, list[int]],
) -> tuple[Fitted, str]:
    """Fit the network of a configuration and explain its explained rows.

    It explains the prediction of each hour against the training days, each column in
    its group of `series`, those of the information set with their lags. It also returns
    how the fit stopped, in a line.
    """
    from xai_epf.run.dnn_train import attribution
    from xai_epf.run.shared.additivity.additivity_tolerance import TOLERANCE
    from xai_epf.run.shared.additivity.explanation_sum import strayed
    from xai_epf.shared.groups.column_group import groups
    from xai_epf.shared.units import PRICE_UNITS

    training, validation, test, shown = (
        X.index.isin(days) for days in (*parts, explained)
    )
    fit = network.fit_rows(
        (X[training], y[training]),
        (X[validation], y[validation]),
        numbers,
        seed,
        scoring=(),
        predicting=(X[shown], X[training], X[test]),
        explaining=((X[training], X[shown]),),
    )
    (attributed,) = fit.attributions
    explanation: attribution.NetworkAttribution = attribution.explained(
        X[shown], attributed
    )
    shown_predicted, training_predicted, test_predicted = fit.predictions
    # The base plus the contributions returns the prediction of each row, and the base
    # is the mean of the prediction over all the training days. All in `float64`: in
    # `float32`, the mean of a thousand days strays further than the margin.
    gap = max(
        strayed(explanation.base, explanation.values, 1, shown_predicted),
        np.abs(
            explanation.base - training_predicted.mean(axis=0, dtype=np.float64)
        ).max(),
    )
    model = Fitted(
        test_predicted.ravel(),
        y[test].to_numpy().ravel(),
        {
            "columns": np.array(explanation.columns),
            "groups": groups(explanation.columns, series),
            "inputs": explanation.inputs,
            "unit": PRICE_UNITS,
            "values": explanation.values,
            "base": explanation.base,
            "epochs": fit.epoch,
        },
        gap,
        TOLERANCE,
        stored=_sums,
    )
    return model, _said(int(fit.epoch), numbers["batch"])


def _said(epochs: int, batch: int) -> str:
    """Return how a fit at a batch that keeps the epoch `epochs` stopped, in a line."""
    from xai_epf.run.shared.stop_reasons import STOPPED

    why, ran = network.stopped(epochs, batch)
    return f"{ran} epochs, the best at {epochs}; {STOPPED[why]}"


def _sums(
    found: Mapping[str, np.ndarray],
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return the network's sum on its file, `found`.

    The base plus the contributions, against the test prediction of the explained days.
    That of the base against the mean of the training days is only made in the pass: the
    file does not save its prediction.
    """
    from xai_epf.run.shared.additivity.explained_prediction import explained_prediction
    from xai_epf.run.shared.additivity.explanation_sum import summed
    from xai_epf.shared.calendar.hours_per_day import HOURS_PER_DAY

    total, magnitude = summed(found["base"], found["values"], 1)
    return [
        (
            total.ravel(),
            magnitude.ravel(),
            explained_prediction(found, HOURS_PER_DAY),
        )
    ]
