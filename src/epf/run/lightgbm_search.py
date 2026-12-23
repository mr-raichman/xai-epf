"""The tree's search, on the grid of the group of Trebbien et al. (2023).

The article does not publish its search, and its code, which carries it, is nowhere. The
grid is that of the code of two of its authors for another problem, with LightGBM.
"""

from epf.run.lightgbm_name import NAME
from epf.run.lightgbm_plan import FAMILIES
from epf.run.searcher import Searcher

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


def _drawn(family, trial):
    """Return the point of the grid a trial proposes."""
    return {name: trial.categorical(name, values) for name, values in _GRID.items()}


def _trial(family, drawn, train, validate, seed):
    """Fit the point of a trial, `drawn`, and score it by the validation MAE.

    It is fitted with the training rows, `train`, and early stopping stops it when the
    validation, `validate`, stops improving, as in the pass. It returns the point, the
    score and the trees it keeps.
    """
    from epf.run.hyperparameters import MOST_TREES
    from epf.run.shared.mae import mae
    from epf.run.tree import fit_rows

    (X, y), (X_validate, y_validate) = train, validate
    fit = fit_rows(
        X,
        y,
        drawn,
        MOST_TREES,
        seed,
        validation=validate,
        predicting=(X_validate,),
        explaining=None,
        interacting=None,
    )
    return drawn, mae(fit.predictions[0], y_validate), {"trees": fit.trees}


# What the runner reads of this search.
SEARCH = Searcher(
    matrix=_MATRIX, grid=_GRID, space=_SPACE, fixed=_FIXED, drawn=_drawn, trial=_trial
)
