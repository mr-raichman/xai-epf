"""The form a model says its search in, which the search of every model is run from."""

from collections.abc import Callable
from typing import NamedTuple


class Searcher(NamedTuple):
    """What a model's search says, which the search of every model runs the same way.

    The matrix it searches on, `matrix`, `"daily"` or `"hourly"`; its grid, `grid`, or
    `None` where TPE samples `space`; the trials of a search without a grid, `trials`;
    the trials of a wave, `per_wave`; the space and the fixed numbers the study keeps and
    compares, `space` and `fixed`; `drawn`, which gives the numbers of a trial;
    and `trial`, which fits them and scores them.
    """

    matrix: str
    grid: dict | None
    space: dict
    fixed: dict
    drawn: Callable
    trial: Callable
    trials: int | None = None
    per_wave: int = 1
