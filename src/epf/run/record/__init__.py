"""The file of a fitted model: checked, scored and written whole or not at all."""

from pathlib import Path

from epf import Refusal
from epf.door import Door


def _days(index):
    """Return the days of an index as `datetime64[D]`."""
    return index.to_numpy().astype("datetime64[D]")


def save_model(door: Door, path: Path, parts, explained, fitted, rank) -> None:
    """Check, score and save a fitted model, `fitted`, with its partition.

    The file is always a whole fitted model and, of an explained family, one that
    returns what it explains: the explanation must return the prediction before it is
    saved, and the sums are made again on what the file will hold; one that does not is
    refused. `explained` are the explained days, and `None` in a family that explains
    nothing, which saves none and is not checked. The scores are the R² and the MAE. The
    tables of more than one dimension are saved in `float32`. `rank` is the rank of the
    configuration.
    """
    import numpy as np

    from epf.door import packed
    from epf.run.record.explanation import read_back
    from epf.run.record.scored import scored

    if explained is not None:
        _check(fitted, rank)
    scores = scored(fitted.predicted, fitted.actual)
    arrays = {f"days_{part}": _days(days) for part, days in parts._asdict().items()}
    if explained is not None:
        arrays["days_explained"] = _days(explained)
    arrays |= {
        "rank": rank,
        # The network gives it in `float32`: a single type in all the families.
        "predicted": np.asarray(fitted.predicted, dtype=np.float64),
        "actual": fitted.actual,
        "gap": fitted.gap,
        **scores,
    }
    for name, computed in fitted.arrays.items():
        value = np.asarray(computed)
        arrays[name] = (
            value.astype(np.float32)
            if value.dtype.kind == "f" and value.ndim > 1
            else value
        )
    content = packed(arrays)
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


def _check(fitted, rank) -> None:
    """Refuse a fitted model if its explanation does not return the prediction.

    The base plus the contributions cannot stray from it further than the margin of its
    space, `fitted.tolerance`. `rank` is the rank of the configuration, which the
    message says.
    """
    if fitted.gap > fitted.tolerance:
        raise Refusal(
            f"the explanation of the configuration {rank} does not return the "
            f"prediction: it strays {fitted.gap:.2g} from it, more than the margin of "
            f"{fitted.tolerance:.2g}"
        )
