"""The elastic net's search, on the grid of Uniejewski et al. (2016)."""

from epf.run import regression
from epf.run.elastic_net_name import NAME
from epf.run.elastic_net_plan import FAMILIES
from epf.run.searcher import Searcher

# The search's matrix, the hourly one, as the pass's.
_MATRIX = "hourly"

# The mixings of Uniejewski et al. (2016), the penalties of each one, 50 instead of
# their 34, a finer step for little cost, and the ratio between the smallest and the
# largest, the default `LambdaRatio` of `lasso.m`.
_MIXINGS = (0.25, 0.5, 0.75)
_STEPS = 50
_RATIO = 1e-4

# The grid: each mixing with each step of its sequence.
_GRID = {"mixing": _MIXINGS, "step": tuple(range(_STEPS))}

# How it is searched, which the study saves and compares with the current one: the
# mixings, the steps and the ratio of the penalties, and the family's fixed numbers.
_SPACE = {"mixings": _MIXINGS, "steps": _STEPS, "ratio": _RATIO}
_FIXED = FAMILIES[NAME]["fixed"]


def _penalties(X, y):
    """Return the `_STEPS` penalties of each mixing, on the given rows.

    They go from the one that leaves all the coefficients of the 24 hours at zero
    downwards, in a geometric series down to `_RATIO` of it.
    """
    import numpy as np

    found = {}
    for mixing in _MIXINGS:
        largest = regression.largest_penalty(X, y, mixing)
        found[mixing] = np.geomspace(largest, largest * _RATIO, _STEPS)
    return found


def _drawn(family, trial):
    """Return the point of the grid a trial proposes: the mixing and the step."""
    return tuple(trial.categorical(name, values) for name, values in _GRID.items())


def _trial(family, drawn, train, validate, seed):
    """Fit the point of a trial, `drawn`, and score it by the validation MAE.

    The penalty of its step is computed on the training rows, `train`. It returns the
    penalty and the mixing, the score and the iterations of each hour's model.
    """
    from epf.run.shared.mae import mae

    (X, y), (X_validate, y_validate) = train, validate
    mixing, step = drawn
    penalty = float(_penalties(X, y)[mixing][step])
    model = regression.fit_rows(X, y, penalty, mixing)
    return (
        {"penalty": penalty, "mixing": mixing},
        mae(regression.predict_rows(model, X_validate), y_validate),
        {"iterations": regression.iterations(model)},
    )


# What the runner reads of this search.
SEARCH = Searcher(
    matrix=_MATRIX, grid=_GRID, space=_SPACE, fixed=_FIXED, drawn=_drawn, trial=_trial
)
