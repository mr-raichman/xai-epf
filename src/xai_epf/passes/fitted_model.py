"""The file of a fitted model: its days, its forecast, its scores and its explanation.

A file of NumPy arrays, `.npz`, each by its name. The forecast is written flat, a row an
hour, and a table of decimals in `float32`.
"""

from collections.abc import Mapping
from io import BytesIO
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from xai_epf.door import Door

_SCORES = ("r2", "mae")


class Forecast(NamedTuple):
    """What a model forecasts of its test days, `days`, by day and hour, in EUR/MWh.

    With the days it was trained and validated on. `training_mae` and `training_mse` are
    of the forecast on the training days, of the copy that divides the main rMAE alone.
    """

    days_training: np.ndarray
    days_validation: np.ndarray
    days: np.ndarray
    predicted: np.ndarray
    actual: np.ndarray
    training_mae: float | None
    training_mse: float | None

    @property
    def error(self) -> np.ndarray:
        return self.actual - self.predicted


class Explanation(NamedTuple):
    """The explanation of the rows of some days, in the unit of its contributions.

    `columns`, and the group of each, `groups`, are those of `inputs`. A family that
    predicts whole days has a row a day there, and its `values`, the contributions, are
    `(days, columns, 24)`; another, a row an hour, and `(rows, columns)`. `transformed`
    is the prediction in the space of the contributions, where that is not the price's.
    `interactions`, `(rows, columns, columns)`, are those of the rows
    `interaction_rows`.
    """

    days: np.ndarray
    columns: np.ndarray
    groups: np.ndarray
    inputs: np.ndarray
    unit: str
    values: np.ndarray
    base: np.ndarray
    transformed: np.ndarray | None
    interaction_rows: np.ndarray | None
    interactions: np.ndarray | None

    def prediction(
        self, tested: np.ndarray, predicted: np.ndarray, reference: np.ndarray | None
    ) -> np.ndarray:
        """Return what the base plus the contributions must give.

        The prediction in the space of the contributions where that is not the price's,
        and otherwise what is `predicted` of the explained rows, less the `reference` of
        each where there is one. `predicted` is by day and hour of the days `tested`.
        """
        if self.transformed is not None:
            return self.transformed
        count = len(self.days)
        if not np.array_equal(self.days, tested[:count]):
            raise ValueError(
                "the explained days of the file are not the first of its test days"
            )
        explained = predicted[:count].ravel()
        if reference is None:
            return explained
        return explained - reference[: len(explained)]


class FittedModel(NamedTuple):
    """A family fitted at a seed and a configuration, the one of that `rank`.

    `scores` are its R² and its MAE, `"r2"` and `"mae"`, over all its test rows
    together; `strayed`, how far its explanation is, where it is most, from what it
    explains; and `reference`, that of each test row, in an information set that has
    one. `kept` is what else the file holds of the fit, by name, which is never read
    back.
    """

    rank: int
    forecast: Forecast
    scores: dict[str, float]
    strayed: float
    explanation: Explanation | None
    reference: np.ndarray | None
    kept: Mapping[str, ArrayLike]


def packed(model: FittedModel) -> bytes:
    """Return what the file of a fitted model holds."""
    forecast, explanation = model.forecast, model.explanation
    arrays: dict[str, ArrayLike | None] = {
        "days_training": _days(forecast.days_training),
        "days_validation": _days(forecast.days_validation),
        "days_test": _days(forecast.days),
    }
    if explanation is not None:
        arrays["days_explained"] = _days(explanation.days)
    arrays |= {
        "rank": model.rank,
        "predicted": forecast.predicted.ravel(),
        "actual": forecast.actual.ravel(),
        "gap": model.strayed,
        **{name: model.scores[name] for name in _SCORES},
    }
    if explanation is not None:
        arrays |= {
            "columns": explanation.columns,
            "groups": explanation.groups,
            "inputs": explanation.inputs,
            "unit": explanation.unit,
            "values": explanation.values,
            "base": explanation.base,
            "transformed": explanation.transformed,
        }
    arrays |= model.kept
    if explanation is not None:
        arrays |= {
            "interaction_rows": explanation.interaction_rows,
            "interactions": explanation.interactions,
        }
    arrays |= {
        "training_mae": forecast.training_mae,
        "training_mse": forecast.training_mse,
        "reference": model.reference,
    }
    file = BytesIO()
    # `np.load` reads no pickled object, so none is written.
    np.savez(
        file,
        allow_pickle=False,
        **{
            name: _narrowed(value)
            for name, value in arrays.items()
            if value is not None
        },
    )
    return file.getvalue()


def unpacked(content: bytes) -> FittedModel:
    """Return the fitted model that what a file of one holds gives."""
    return _read(BytesIO(content))


def read(door: Door, path: Path) -> FittedModel:
    from xai_epf import paths

    held = _held(door, path)
    try:
        return _read(held)
    except ValueError as error:
        raise ValueError(f"{paths.relative(path)}: {error}") from error


def scores(door: Door, path: Path) -> dict[str, float]:
    """Return the scores alone of a fitted model, none of its other arrays made."""
    with np.load(_held(door, path)) as found:
        return _scores(found)


def _held(door: Door, path: Path) -> BytesIO:
    with door.open(path, "rb") as file:
        return BytesIO(file.read())


def _days(days: np.ndarray) -> np.ndarray:
    return days.astype("datetime64[D]")


def _narrowed(computed: ArrayLike) -> np.ndarray:
    """Return an array as the file holds it, in `float32` a table of decimals."""
    value = np.asarray(computed)
    if value.dtype.kind == "f" and value.ndim > 1:
        return value.astype(np.float32)
    return value


def _read(file: BytesIO) -> FittedModel:
    with np.load(file) as found:
        return FittedModel(
            rank=found["rank"].item(),
            forecast=_forecast(found),
            scores=_scores(found),
            strayed=found["gap"].item(),
            explanation=_explanation(found) if "days_explained" in found else None,
            reference=found.get("reference"),
            kept={},
        )


def _scores(found: Mapping[str, np.ndarray]) -> dict[str, float]:
    return {name: found[name].item() for name in _SCORES}


def _forecast(found: Mapping[str, np.ndarray]) -> Forecast:
    from xai_epf.days import HOURS_PER_DAY

    days, predicted = found["days_test"], found["predicted"]
    if predicted.size != len(days) * HOURS_PER_DAY:
        raise ValueError(f"{predicted.size} rows for {len(days)} test days")
    return Forecast(
        days_training=found["days_training"],
        days_validation=found["days_validation"],
        days=days,
        predicted=predicted.reshape(-1, HOURS_PER_DAY),
        actual=found["actual"].reshape(-1, HOURS_PER_DAY),
        training_mae=_number(found, "training_mae"),
        training_mse=_number(found, "training_mse"),
    )


def _number(found: Mapping[str, np.ndarray], name: str) -> float | None:
    return found[name].item() if name in found else None


def _explanation(found: Mapping[str, np.ndarray]) -> Explanation:
    return Explanation(
        days=found["days_explained"],
        columns=found["columns"],
        groups=found["groups"],
        inputs=found["inputs"],
        unit=found["unit"].item(),
        values=found["values"],
        base=found["base"],
        transformed=found.get("transformed"),
        interaction_rows=found.get("interaction_rows"),
        interactions=found.get("interactions"),
    )
