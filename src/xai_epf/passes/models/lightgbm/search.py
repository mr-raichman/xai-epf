"""How the tree is searched: what a trial draws, and its score."""

import math
from typing import TYPE_CHECKING, Any

from xai_epf.passes.models.family import Rows, Searcher, Tried
from xai_epf.passes.models.lightgbm.hyperparameters import GRID

if TYPE_CHECKING:
    from xai_epf.outside.optuna import Trial


def _drawn(trial: "Trial") -> dict[str, Any]:
    return {name: trial.categorical(name, values) for name, values in GRID.items()}


def _tried(training: Rows, validation: Rows, drawn: dict[str, Any], seed: int) -> Tried:
    from xai_epf.passes.accuracy import mae
    from xai_epf.passes.models.lightgbm.tree import fit_rows

    fit = fit_rows(
        training,
        validation,
        drawn,
        seed,
        predicting=(validation.X,),
        explaining=(),
        interacting=(),
    )
    (predicted,) = fit.predictions
    return Tried(drawn, mae(validation.y.to_numpy() - predicted), {"trees": fit.trees})


SEARCHER = Searcher(
    grid=GRID,
    space=GRID,
    drawn=_drawn,
    tried=_tried,
    trials=math.prod(map(len, GRID.values())),
)
