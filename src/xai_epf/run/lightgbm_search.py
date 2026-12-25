"""The tree's search, on the grid of the group of Trebbien et al. (2023).

The article does not publish its search, and its code, which carries it, is nowhere. The
grid is that of the code of two of its authors for another problem, with LightGBM.
"""

import math
from typing import TYPE_CHECKING, Any

import pandas as pd

from xai_epf.run.lightgbm_name import NAME
from xai_epf.run.lightgbm_plan import FAMILIES
from xai_epf.run.searcher import Searcher

if TYPE_CHECKING:
    from xai_epf.outside.optuna import Trial

# The search's matrix, the hourly one, as the pass's.
_MATRIX = "hourly"

# The grid of the code of Kruse, Schäfer and Witthaut (2022) for the activation of the
# secondary reserve, `scripts/6_model_fit.py` of `johkruse/XAI-for-aFRR-activation`; the
# sample of rows 0.75 instead of its 0.9, which leaves out the rows a quarter at a time
# up to half.
_GRID = {
    "num_leaves": (10, 30, 200, 900),
    "max_depth": (10, 5),
    "subsample": (1.0, 0.75, 0.5),
    "learning_rate": (0.001, 0.05, 0.01, 0.1),
    "min_child_samples": (50, 100, 500),
}

# How it is searched, which the study saves and compares with the current one: the grid,
# and the family's fixed numbers.
_SPACE = _GRID
_FIXED = FAMILIES[NAME]["fixed"]


def _drawn(trial: "Trial") -> dict[str, Any]:
    """Return the point of the grid a trial proposes."""
    return {name: trial.categorical(name, values) for name, values in _GRID.items()}


def tried(
    drawn: dict[str, Any],
    train: tuple[pd.DataFrame, pd.Series],
    validate: tuple[pd.DataFrame, pd.Series],
    seed: int,
) -> tuple[dict[str, Any], float, dict[str, Any]]:
    """Fit the point of a trial, `drawn`, and score it by the validation MAE.

    It is fitted with the training rows, `train`, and early stopping stops it when the
    validation, `validate`, stops improving, as in the pass. It returns the point, the
    score and the trees it keeps.
    """
    from xai_epf.run.tree import fit_rows
    from xai_epf.shared.accuracy import mae

    (X, y), (X_validate, y_validate) = train, validate
    fit = fit_rows(
        X,
        y,
        drawn,
        seed,
        validation=validate,
        predicting=(X_validate,),
        explaining=(),
        interacting=(),
    )
    (predicted,) = fit.predictions
    return drawn, mae(y_validate.to_numpy() - predicted), {"trees": fit.trees}


# What the runner reads of this search.
SEARCH = Searcher(
    matrix=_MATRIX,
    grid=_GRID,
    space=_SPACE,
    fixed=_FIXED,
    drawn=_drawn,
    trials=math.prod(map(len, _GRID.values())),
)
