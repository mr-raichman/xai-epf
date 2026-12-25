"""The form a model says its search in, which the search of every model is run from."""

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from xai_epf.outside.optuna import Trial


class Searcher(NamedTuple):
    """What a model's search says, which the search of every model runs the same way.

    The matrix it searches on, `matrix`, `"daily"` or `"hourly"`; its grid, `grid`, or
    `None` where TPE samples `space`; the space and the fixed numbers the study keeps
    and compares, `space` and `fixed`; `drawn`, which gives the numbers of a trial; the
    trials of a search at each seed, `trials`, all the points of its grid where it has
    one; and the trials of a wave, `per_wave`.
    """

    matrix: str
    grid: Mapping[str, Sequence[float]] | None
    space: dict[str, Any]
    fixed: dict[str, Any]
    drawn: "Callable[[Trial], dict[str, Any]]"
    trials: int
    per_wave: int = 1
