"""One fit of a pass: a configuration at a seed, fitted, checked, scored and saved.

Its file is always a whole fitted model, whose explanation, if it has one, was seen to
give back the prediction, as it is fitted and as it is written.
"""

from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from xai_epf import Refusal
from xai_epf.days import HOURS_PER_DAY
from xai_epf.passes.fitted_model import Explanation, FittedModel
from xai_epf.passes.models.family import Attribution, Stop
from xai_epf.passes.protocol import additivity


class Fit(NamedTuple):
    """How a fit went.

    How many seconds it took; why it stopped, None of a family that does not stop; and
    when it began, in local time with its difference from UTC.
    """

    seconds: float
    stopped: Stop | None
    started: str


def fit(
    family: str,
    where: Path,
    seed: int,
    rank: int,
    numbers: dict[str, Any] | None,
    explained_days: int | None,
    fingerprints: dict[str, str],
    set_name: str,
) -> Fit:
    """Fit a configuration, and save it in the pass whose folder is `where`.

    The configuration is that of a `rank`, with no `numbers` of a family that is not
    searched. `explained_days` is how many test days are explained, the first ones, and
    `None` all of them. The `fingerprints` are those the pass began, or went on, with.
    """
    import datetime as dt
    import time

    from xai_epf.door import Door
    from xai_epf.passes import folder, split
    from xai_epf.passes.fitted_model import Forecast
    from xai_epf.passes.models.families import FAMILIES
    from xai_epf.passes.protocol.rebuilt import rebuilt

    # The process of the task has a door of its own: the pass's is in the parent.
    door = Door()
    matrices = rebuilt(door, set_name, fingerprints)
    # With the difference from UTC, because local time alone repeats when the clock goes
    # back in October.
    started = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    clock = time.time()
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
    door.write(folder.fitted_model(where, family, seed, rank), _content(model))
    return Fit(time.time() - clock, fitted.stopped, started)


def _by_row(reference: pd.Series, days: pd.DatetimeIndex) -> np.ndarray:
    """Return the reference of each hour of some days, which is that of its day."""
    return np.repeat(reference.loc[days].to_numpy(), HOURS_PER_DAY)


def _priced(predicted: np.ndarray, reference: np.ndarray | None) -> np.ndarray:
    """Return a prediction in price, from its distance to the reference if there is one.

    In `float64`, a single type in all the families: the network predicts in `float32`.
    """
    predicted = np.asarray(predicted, dtype=np.float64)
    return predicted if reference is None else reference + predicted


def _checked(
    attribution: Attribution,
    rank: int,
    days: pd.DatetimeIndex,
    series: dict[str, list[int]],
) -> tuple[float, Explanation]:
    """Return how far an explanation strays from its prediction, refused if too far.

    And that explanation, of the rows of `days`, by a set that reads `series`.
    """
    from xai_epf.columns import groups
    from xai_epf.units import PRICE_UNITS

    strayed = additivity.strayed(
        attribution.base,
        attribution.values,
        attribution.prediction,
        attribution.expected_base,
        attribution.interactions,
    )
    margin = additivity.margin(attribution.unit)
    if strayed > margin:
        raise Refusal(
            f"the explanation of the configuration {rank} does not return the "
            f"prediction: it strays {strayed:.2g} from it, more than the margin of "
            f"{margin:.2g}"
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
    """Return the R² and the MAE of all the rows together.

    A single NaN would turn both NaN without saying so, and so it is not scored.
    """
    from xai_epf.passes import accuracy
    from xai_epf.wording import counted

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


def _content(model: FittedModel) -> bytes:
    """Return what the file of a model will hold, once its explanation is read back."""
    from xai_epf.passes import fitted_model
    from xai_epf.passes.models.family import Interactions

    content = fitted_model.packed(model)
    written = fitted_model.unpacked(content)
    forecast, explanation = written.forecast, written.explanation
    if explanation is None:
        return content
    rows, interactions = explanation.interaction_rows, explanation.interactions
    distance, margin = additivity.read_back(
        explanation.base,
        explanation.values,
        explanation.prediction(forecast.days, forecast.predicted, written.reference),
        None
        if rows is None or interactions is None
        else Interactions(rows, interactions),
        explanation.unit,
    )
    # `not ... <=` and not `>`, so that a NaN is refused too.
    if not distance <= margin:
        raise Refusal(
            f"the saved explanation of the configuration {model.rank} does not return "
            f"the prediction: it strays {distance:.2g} from it, more than the margin "
            f"of {margin:.2g}"
        )
    return content
