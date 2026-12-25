"""The file of a fitted model: checked, scored and written whole or not at all."""

from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from xai_epf import Refusal
from xai_epf.door import Door
from xai_epf.run.shared.fitted_model import Fitted
from xai_epf.run.shared.split import Partition


def _days(index: pd.DatetimeIndex) -> np.ndarray:
    """Return the days of an index as `datetime64[D]`."""
    return index.to_numpy().astype("datetime64[D]")


def _narrowed(computed: ArrayLike) -> np.ndarray:
    """Return an array as its file holds it, in `float32` a table of decimals."""
    value = np.asarray(computed)
    if value.dtype.kind == "f" and value.ndim > 1:
        return value.astype(np.float32)
    return value


def save_model(
    door: Door,
    path: Path,
    parts: Partition,
    explained: pd.DatetimeIndex | None,
    fitted: Fitted,
    rank: int,
) -> None:
    """Check, score and save a fitted model, `fitted`, with its partition.

    The file is always a whole fitted model and, of an explained family, one that
    returns what it explains: the explanation must return the prediction before it is
    saved, and the sums are made again on what the file will hold; one that does not is
    refused. `explained` are the explained days, and `None` in a family that explains
    nothing, which saves none and is not checked. The scores are the R² and the MAE. The
    tables of more than one dimension are saved in `float32`. `rank` is the rank of the
    configuration.
    """
    from xai_epf.door import packed
    from xai_epf.run.record.explanation import read_back
    from xai_epf.run.record.scored import scored

    days = parts._asdict()
    if explained is not None:
        _check(fitted.gap, fitted.tolerance, rank)
        days["explained"] = explained
    scores = scored(fitted.predicted, fitted.actual)
    content = packed(
        {
            **{f"days_{part}": _days(held) for part, held in days.items()},
            "rank": rank,
            # The network gives it in `float32`: a single type in all the families.
            "predicted": np.asarray(fitted.predicted, dtype=np.float64),
            "actual": fitted.actual,
            "gap": fitted.gap,
            **scores,
            **{name: _narrowed(value) for name, value in fitted.arrays.items()},
        }
    )
    if fitted.stored is not None:
        distance, margin = read_back(content, fitted.stored, fitted.tolerance)
        # `not ... <=` and not `>`, so that a NaN is refused too.
        if not distance <= margin:
            raise Refusal(
                f"the saved explanation of the configuration {rank} does not return "
                f"the prediction: it strays {distance:.2g} from it, more than the "
                f"margin of {margin:.2g}"
            )
    door.write(path, content)


def _check(gap: float, tolerance: float, rank: int) -> None:
    """Refuse a fitted model if its explanation does not return the prediction.

    The base plus the contributions stray from it at most `gap`, and cannot further than
    the margin of its space, `tolerance`. `rank` is the rank of the configuration, which
    the message says.
    """
    if gap > tolerance:
        raise Refusal(
            f"the explanation of the configuration {rank} does not return the "
            f"prediction: it strays {gap:.2g} from it, more than the margin of "
            f"{tolerance:.2g}"
        )
