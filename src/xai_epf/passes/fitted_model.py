"""The file of a fitted model: its days, its forecast, its scores and its explanation.

The forecast is written flat, a row an hour, and a table of decimals in `float32`.
"""

from collections.abc import Generator, Mapping
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from xai_epf.system import System

_SCORES = ("r2", "mae")


class Forecast(NamedTuple):
    """`predicted` and `actual` are of the test days, `days`, by hour, in EUR/MWh.

    `training_mae` and `training_mse` are of the forecast on the training days, of the
    copy that divides the main rMAE alone.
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
    """`values`, the contributions, are `(rows, columns)` or `(days, columns, 24)`.

    The latter of a family that predicts whole days, whose `inputs` have a row a day.
    `transformed` is the prediction in the space of the contributions, where that is not
    the price's. `interactions`, `(rows, columns, columns)`, are those of the rows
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

        `predicted` is by day and hour of the days `tested`, and `reference` that of
        each test row.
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
    """`strayed` is how far the explanation is, where it is most, from what it explains.

    `scores` are over all the test rows together; `reference` is that of each test row;
    and `kept` what else the file holds of the fit, by name, which is never read back.
    """

    rank: int
    forecast: Forecast
    scores: dict[str, float]
    strayed: float
    explanation: Explanation | None
    reference: np.ndarray | None
    kept: Mapping[str, ArrayLike]


def packed(model: FittedModel) -> bytes:
    forecast, explanation = model.forecast, model.explanation
    # The names and their order are those of the files stored.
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
    with _arrays(content) as found:
        return _read(found)


def read(system: System, path: Path, *, explained: bool) -> FittedModel:
    with _stored(system, path) as found:
        model = _read(found)
        if explained and model.explanation is None:
            raise ValueError("it holds no explanation")
        return model


def scores(system: System, path: Path) -> dict[str, float]:
    """None of the file's other arrays is made."""
    with _stored(system, path) as found:
        return _scores(found)


@contextmanager
def _stored(system: System, path: Path) -> Generator[Mapping[str, np.ndarray]]:
    from xai_epf.files import unreadable
    from xai_epf.terminal.commands import CONTINUE

    mend = f"delete it and continue the pass with {CONTINUE}, which fits it again"
    with unreadable.refused(path, mend):
        with system.open(path, "rb") as file:
            content = file.read()
        with _arrays(content) as found:
            yield found


@contextmanager
def _arrays(content: bytes) -> Generator[Mapping[str, np.ndarray]]:
    from zipfile import BadZipFile, is_zipfile

    if not is_zipfile(BytesIO(content)):
        raise ValueError("no file of arrays")
    try:
        with np.load(BytesIO(content)) as found:
            yield found
    # What the zip an `.npz` is raises of one that is damaged, by where the damage is.
    except (BadZipFile, EOFError, KeyError, RuntimeError) as error:
        raise ValueError("no fitted model") from error


def _days(days: np.ndarray) -> np.ndarray:
    return days.astype("datetime64[D]")


def _narrowed(computed: ArrayLike) -> np.ndarray:
    value = np.asarray(computed)
    if value.dtype.kind == "f" and value.ndim > 1:
        return value.astype(np.float32)
    return value


def _read(found: Mapping[str, np.ndarray]) -> FittedModel:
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
    from xai_epf.inputs.days import HOURS_PER_DAY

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
