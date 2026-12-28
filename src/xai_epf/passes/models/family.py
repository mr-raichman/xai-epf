"""What a family is: what it says of itself, and what its fit and search take and give.

Every family is run by this contract alone, none told from another by its name.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

if TYPE_CHECKING:
    from xai_epf.outside.optuna import Trial


class Rows(NamedTuple):
    """The rows of a matrix, by their day, and what is predicted of each.

    That is the price, or its distance to the reference where the information set has
    one, which a benchmark never predicts.
    """

    X: pd.DataFrame
    y: pd.DataFrame | pd.Series

    def on(self, days: pd.DatetimeIndex) -> "Rows":
        held = self.X.index.isin(days)
        return Rows(self.X[held], self.y[held])


class Stop(NamedTuple):
    """Why a fit stopped: by its `"patience"`, its `"ceiling"` or its `"tolerance"`.

    `made` is how many of its `unit`, `"epoch"`, `"tree"` or `"iteration"`, it made, the
    most of any where the fit is of several models; and `best` the one it keeps, None
    where it is of several.
    """

    reason: str
    made: int
    unit: str
    best: int | None = None


class Interactions(NamedTuple):
    """The interactions of some of the explained rows, `(rows, columns, columns)`.

    `rows` says which, by their place among the explained ones, in order.
    """

    rows: np.ndarray
    values: np.ndarray


class Attribution(NamedTuple):
    """What a fit says of the rows it explains, in the unit of the contributions.

    `columns` are the names of the columns of `inputs`, as text. `values` are the
    contributions, `(rows, columns)`, or `(days, columns, 24)` of a family that predicts
    whole days. The base plus the contributions must give `prediction`, and the base be
    `expected_base`, where the fit knows it.
    """

    columns: np.ndarray
    inputs: np.ndarray
    unit: str
    values: np.ndarray
    base: np.ndarray | float
    prediction: np.ndarray
    expected_base: np.ndarray | None = None
    interactions: Interactions | None = None


class Fitted(NamedTuple):
    """What a fit gives: what it predicts of the test rows, flat and in their order.

    `kept` is what else its file holds of the fit, by name. A benchmark has no
    attribution. The one that divides the main rMAE gives the MAE and the MSE of its
    forecast on the training rows too, in EUR/MWh and in (EUR/MWh)².
    """

    predicted: np.ndarray
    kept: Mapping[str, ArrayLike]
    stopped: Stop | None = None
    attribution: Attribution | None = None
    training_mae: float | None = None
    training_mse: float | None = None


class Tried(NamedTuple):
    """What a trial gives: its numbers as a fit takes them, and its score.

    `stop` is where its fit stopped, as the study keeps it, by the same names as a
    fitted model's file.
    """

    numbers: dict[str, Any]
    score: float
    stop: dict[str, Any]


class Searcher(NamedTuple):
    """How a family is searched.

    `grid` is the points to try, or None where TPE samples `space`, which the study
    keeps and is compared by. `drawn` gives the numbers a trial draws, and `tried` fits
    them on the training rows and scores them on the validation ones, at a seed.
    `trials` are those of each seed, asked in waves of `per_wave`.
    """

    grid: Mapping[str, Sequence[float]] | None
    space: dict[str, Any]
    drawn: "Callable[[Trial], dict[str, Any]]"
    tried: Callable[[Rows, Rows, dict[str, Any], int], Tried]
    trials: int
    per_wave: int = 1


class Family(NamedTuple):
    """A family as its model declares it.

    `meaning` is what it is, in a line for who chooses one.

    `matrix` is the one its rows are of; `fixed`, the numbers every trial and fit of it
    reads, which its record and its studies keep; and `reads`, the columns without which
    it is not fitted.

    `fitted` is called `fitted(training, validation, test, explained, price, seed,
    numbers, rank)`: the first two are rows with what is predicted, and the test and
    the explained ones, the first of the test, their inputs alone; `price`, every day of
    the price by its hours; `numbers`, those of the configuration, empty of a family
    that is not searched; and `rank`, the configuration's among the seed's, 0 the best.

    `searched_as` is the family whose search gives its configurations, itself mostly,
    and None of one that is not searched; `searcher`, how it is searched itself; and
    `kept`, how many of the best of each seed it takes, None as many as the pass does.

    A `benchmark` predicts the price itself and explains nothing. `interpreted` is
    whether its explanations are read in Part II, and `ljung_box_tested` whether that
    test of its errors is made. `denominator` is the rMAE it divides, if any;
    `selection`, whether the columns it selects are counted, as Uniejewski et al. (2016)
    do; and `counter`, the column of its day counter, if it has one.
    """

    name: str
    model: str
    meaning: str
    matrix: Literal["daily", "hourly"]
    fixed: dict[str, Any]
    fitted: Callable[
        [
            Rows,
            Rows,
            pd.DataFrame,
            pd.DataFrame,
            pd.DataFrame,
            int,
            dict[str, Any],
            int,
        ],
        Fitted,
    ]
    benchmark: bool
    interpreted: bool
    ljung_box_tested: bool
    searcher: Searcher | None = None
    searched_as: str | None = None
    kept: int | None = None
    reads: tuple[str, ...] = ()
    denominator: Literal["main", "secondary"] | None = None
    selection: bool = False
    counter: str | None = None
