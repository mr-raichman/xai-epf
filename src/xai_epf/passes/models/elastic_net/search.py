"""How the elastic net is searched: what a trial draws, and its score.

On the grid of Uniejewski et al. (2016).
"""

import math
from typing import TYPE_CHECKING, Any

from xai_epf.passes.models.elastic_net import regression
from xai_epf.passes.models.elastic_net.hyperparameters import MIXINGS, RATIO, STEPS
from xai_epf.passes.models.family import Rows, Searcher, Tried

if TYPE_CHECKING:
    from xai_epf.outside.optuna import Trial

_GRID = {"mixing": MIXINGS, "step": tuple(range(STEPS))}


def _drawn(trial: "Trial") -> dict[str, Any]:
    return {name: trial.categorical(name, values) for name, values in _GRID.items()}


def _penalty(hours: regression.Prepared, mixing: float, step: int) -> float:
    """Return the penalty of a step of a mixing, on the fitting rows of `hours`.

    The steps go down from the penalty that leaves all the coefficients of the 24 hours
    at zero, in a geometric series.
    """
    import numpy as np

    largest = regression.largest_penalty(hours, mixing)
    return float(np.geomspace(largest, largest * RATIO, STEPS)[step])


def _tried(
    training: Rows, validation: Rows, drawn: dict[str, Any], _seed: int
) -> Tried:
    from xai_epf.passes.accuracy import mae

    hours, mixing = regression.prepared(training), drawn["mixing"]
    penalty = _penalty(hours, mixing, drawn["step"])
    model = regression.fit_rows(hours, penalty, mixing)
    return Tried(
        {"penalty": penalty, "mixing": mixing},
        mae(validation.y.to_numpy() - regression.predict_rows(model, validation.X)),
        {"iterations": regression.iterations(model)},
    )


SEARCHER = Searcher(
    grid=_GRID,
    # A step says its penalty only beside how many there are and their ratio.
    space={"mixings": MIXINGS, "steps": STEPS, "ratio": RATIO},
    drawn=_drawn,
    tried=_tried,
    trials=math.prod(map(len, _GRID.values())),
)
