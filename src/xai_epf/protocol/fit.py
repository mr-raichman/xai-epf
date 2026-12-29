"""One fit: a configuration at a seed, fitted, explained, checked and scored.

The model it gives is always whole, and its explanation, if it has one, was seen to give
back the prediction.
"""

from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from xai_epf.inputs.days import HOURS_PER_DAY
from xai_epf.models.family import Attribution, Stop
from xai_epf.passes.fitted_model import Explanation, FittedModel
from xai_epf.protocol.matrices import Matrices


class Fit(NamedTuple):
    """`stopped` is `None` of a family that does not stop."""

    model: FittedModel
    stopped: Stop | None


def fit(
    family: str,
    seed: int,
    rank: int,
    numbers: dict[str, Any] | None,
    explained_days: int | None,
    matrices: Matrices,
) -> Fit:
    """`numbers` is `None` of a family that is not searched."""
    from xai_epf.models.families import FAMILIES
    from xai_epf.passes.fitted_model import Forecast
    from xai_epf.protocol import split

    declared = FAMILIES[family]
    parts = split.split(seed, matrices.deleted, matrices.information.gap)
    explained = parts.test[:explained_days]
    rows = matrices.rows(declared.matrix, in_price=declared.benchmark)
    fitted = declared.fitted(
        rows.on(parts.training),
        rows.on(parts.validation),
        rows.on(parts.test).X,
        rows.on(explained).X,
        matrices.price,
        seed,
        numbers or {},
        rank,
    )
    reference = None
    if matrices.reference is not None and not declared.benchmark:
        reference = _by_row(matrices.reference, parts.test)
    predicted = _priced(fitted.predicted, reference)
    # Flat, as the scores are taken: the last digit of a mean depends on how the array
    # lies in memory.
    actual = matrices.actual.loc[parts.test].to_numpy().ravel()
    strayed, explanation = 0.0, None
    if fitted.attribution is not None:
        strayed, explanation = _checked(
            fitted.attribution, rank, explained, matrices.information.series
        )
    model = FittedModel(
        rank,
        Forecast(
            parts.training.to_numpy(),
            parts.validation.to_numpy(),
            parts.test.to_numpy(),
            predicted.reshape(-1, HOURS_PER_DAY),
            actual.reshape(-1, HOURS_PER_DAY),
            fitted.training_mae,
            fitted.training_mse,
        ),
        _scored(predicted, actual),
        strayed,
        explanation,
        reference,
        fitted.kept,
    )
    return Fit(model, fitted.stopped)


def _by_row(reference: pd.Series, days: pd.DatetimeIndex) -> np.ndarray:
    return np.repeat(reference.loc[days].to_numpy(), HOURS_PER_DAY)


def _priced(predicted: np.ndarray, reference: np.ndarray | None) -> np.ndarray:
    """`float64` before the reference is added: the network predicts in `float32`."""
    predicted = np.asarray(predicted, dtype=np.float64)
    return predicted if reference is None else reference + predicted


def _checked(
    attribution: Attribution,
    rank: int,
    days: pd.DatetimeIndex,
    series: dict[str, list[int]],
) -> tuple[float, Explanation]:
    from xai_epf.inputs.columns import groups
    from xai_epf.inputs.units import PRICE_UNITS
    from xai_epf.protocol import additivity

    strayed = additivity.strayed(
        attribution.base,
        attribution.values,
        attribution.prediction,
        attribution.expected_base,
        attribution.interactions,
    )
    additivity.refuse_past(
        "explanation", rank, strayed, additivity.margin(attribution.unit)
    )
    rows, interactions = attribution.interactions or (None, None)
    return strayed, Explanation(
        days.to_numpy(),
        attribution.columns,
        groups(attribution.columns, series),
        attribution.inputs,
        attribution.unit,
        attribution.values,
        np.asarray(attribution.base),
        None if attribution.unit == PRICE_UNITS else attribution.prediction,
        rows,
        interactions,
    )


def _scored(predicted: np.ndarray, actual: np.ndarray) -> dict[str, float]:
    """Refuse any NaN: a single one would turn both scores NaN without saying so."""
    from xai_epf import Refusal
    from xai_epf.models import accuracy
    from xai_epf.utils.wording import counted

    absent = int(np.isnan(actual).sum())
    # Only an error of the code reaches here, and the count is enough: the dataset has
    # no absent price within its stretch, and each series is read trimmed to its own.
    if absent:
        values = counted(absent, "absent value", "absent values")
        raise ValueError(f"the actual price has {values}")
    wrong = int((~np.isfinite(predicted)).sum())
    if wrong:
        values = counted(wrong, "non-finite value", "non-finite values")
        raise Refusal(f"the prediction has {values}")
    error = actual - predicted
    return {"r2": accuracy.r2(error, actual), "mae": accuracy.mae(error)}
