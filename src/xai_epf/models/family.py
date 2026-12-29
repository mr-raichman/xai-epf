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
    """`y` is the price, or its distance to the reference where the set has one.

    That of a benchmark is always the price.
    """

    X: pd.DataFrame
    y: pd.DataFrame | pd.Series

    def on(self, days: pd.DatetimeIndex) -> "Rows":
        # By a mask: the last digit of a mean depends on how the rows lie in memory.
        held = self.X.index.isin(days)
        return Rows(self.X[held], self.y[held])


class Stop(NamedTuple):
    """`reason` is `"patience"`, `"ceiling"` or `"tolerance"`.

    `made` is how many of its `unit`, `"epoch"`, `"tree"` or `"iteration"`, the fit
    made, the most of any where it is of several models; and `best` the one it keeps,
    None where it is of several.
    """

    reason: str
    made: int
    unit: str
    best: int | None = None


class Interactions(NamedTuple):
    """`rows` are places among the explained rows, in order.

    `values` are `(rows, columns, columns)`.
    """

    rows: np.ndarray
    values: np.ndarray


class Attribution(NamedTuple):
    """`values`, the contributions, are `(rows, columns)` or `(days, columns, 24)`.

    The latter of a family that predicts whole days. They and the base are in `unit`:
    together they must give `prediction`, and the base be `expected_base`, where the fit
    knows it.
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
    """`predicted` is of the test rows, flat and in their order.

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
    """`numbers` are those a fit takes, which may not be those the trial drew.

    `stop` is where its fit stopped, by the same names as a fitted model's file.
    """

    numbers: dict[str, Any]
    score: float
    stop: dict[str, Any]


class Searcher(NamedTuple):
    """`grid` is the points to try, or None where TPE samples `space`.

    The study keeps `space`, and is compared by it. `tried` fits the numbers drawn on
    the first rows and scores them on the second, at a seed. `trials` are those of each
    seed, asked in waves of `per_wave`.
    """

    grid: Mapping[str, Sequence[float]] | None
    space: dict[str, Any]
    drawn: "Callable[[Trial], dict[str, Any]]"
    tried: Callable[[Rows, Rows, dict[str, Any], int], Tried]
    trials: int
    per_wave: int = 1


class Family(NamedTuple):
    """`meaning` is what it is, in a line for who chooses one.

    `fixed` is the numbers every trial and fit of it reads: its studies are compared by
    them, their names among them. `reads` is the columns without which it is not fitted.

    `fitted` is called `fitted(training, validation, test, explained, price, seed,
    numbers, rank)`: the explained rows are the first of the test; `price`, every day of
    the price by its hours; `numbers`, those of the configuration, empty of a family
    that is not searched; and `rank`, the configuration's among the seed's, 0 the best.

    `searched_as` is the family whose search gives its configurations, itself mostly,
    and None of one that is not searched; `searcher`, how it is searched itself; and
    `kept`, how many of the best of each seed it takes, None as many as the pass does.

    A `benchmark` predicts the price itself and explains nothing. `interpreted` is
    whether what its explanations say is measured. `denominator` is the rMAE it divides;
    `selection`, whether the columns it selects are counted, as Uniejewski et al. (2016)
    do; and `counter`, the column of its day counter.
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
