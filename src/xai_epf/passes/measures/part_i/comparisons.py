"""The tests that tell two families apart.

Diebold-Mariano, the correlation of errors and the corrected t.
"""

from collections.abc import Iterable

import numpy as np

from xai_epf.outside import scipy
from xai_epf.passes.fitted_model import Forecast
from xai_epf.passes.measures.seeds import common_seeds
from xai_epf.passes.measures.table import Row, row
from xai_epf.units import UNITLESS

# The errors of a family at each seed, `(days, 24)`.
type _Errors = dict[int, np.ndarray]


def rows(forecasts: dict[str, dict[int, Forecast]]) -> list[Row]:
    """Return the tests between families, secondary metrics of Part I.

    `forecasts` gives, by family and by seed, that of the best configuration. At each
    seed and ordered pair, the Diebold-Mariano p-values that the second family is more
    accurate than the first; at each seed and pair, once in the families' order, the
    Pearson correlation of their mean errors of each day; and, with more than one seed,
    the corrected t of each pair. It fails if the seeds do not have the same weeks in
    each part.
    """
    import itertools

    errors = {
        family: {seed: forecast.error for seed, forecast in by_seed.items()}
        for family, by_seed in forecasts.items()
    }
    ratios = {
        _ratio(forecast.days, forecast.days_training, forecast.days_validation)
        for by_seed in forecasts.values()
        for forecast in by_seed.values()
    }
    if len(ratios) > 1:
        raise ValueError(f"the seeds have {len(ratios)} ratios of weeks")
    (ratio,) = ratios
    pairs = list(itertools.combinations(errors, 2))
    return (
        [
            one
            for compared in _compared(errors, itertools.permutations(errors, 2))
            for one in _diebold_mariano_rows(*compared)
        ]
        + [_correlation_row(*compared) for compared in _compared(errors, pairs)]
        + [
            one
            for family, other in pairs
            for one in _t_test_rows(family, other, errors[family], errors[other], ratio)
        ]
    )


def _ratio(test: np.ndarray, training: np.ndarray, validation: np.ndarray) -> float:
    """Return the weeks of the test days over those of training and of validation."""
    from xai_epf.passes.split import week_of

    tested, *others = (
        len(np.unique(week_of(days))) for days in (test, training, validation)
    )
    return tested / sum(others)


def _compared(
    errors: dict[str, _Errors], pairs: Iterable[tuple[str, str]]
) -> list[tuple[str, str, int, np.ndarray, np.ndarray]]:
    """Return each of `pairs` at each seed both have, with the errors of each family."""
    return [
        (family, other, seed, errors[family][seed], errors[other][seed])
        for family, other in pairs
        for seed in common_seeds(errors[family], errors[other])
    ]


def _diebold_mariano_rows(
    family: str, other: str, seed: int, first: np.ndarray, second: np.ndarray
) -> list[Row]:
    keys = {"other_family": other, "seed": seed, "rank": 0}
    day, hours = _diebold_mariano(first, second)
    return [row("dm_day", family, day, UNITLESS, **keys)] + [
        row("dm_hour", family, float(value), UNITLESS, hour=hour, **keys)
        for hour, value in enumerate(hours)
    ]


def _diebold_mariano(first: np.ndarray, second: np.ndarray) -> tuple[float, np.ndarray]:
    """Return the Diebold-Mariano p-value that `second` is more accurate than `first`.

    Of the errors of two forecasts, `(days, 24)`. As the `DM` of Lago et al. (2021): the
    absolute loss, the variance of the differences without correcting and a single tail.
    It returns that of the multivariate test, over the mean of each day, and those of
    the univariate one at each hour.
    """
    differences = np.abs(first) - np.abs(second)
    return _one_tail(differences.mean(axis=1)).item(), _one_tail(differences)


def _one_tail(differences: np.ndarray) -> np.ndarray:
    """Return the p-value that some differences of loss, one a day, are positive."""
    variance = differences.var(axis=0) / len(differences)
    return 1 - scipy.normal_cdf(differences.mean(axis=0) / np.sqrt(variance))


def _correlation_row(
    family: str, other: str, seed: int, first: np.ndarray, second: np.ndarray
) -> Row:
    found = float(np.corrcoef(first.mean(axis=1), second.mean(axis=1))[0, 1])
    return row(
        "error_correlation",
        family,
        found,
        UNITLESS,
        other_family=other,
        seed=seed,
        rank=0,
    )


def _t_test_rows(
    family: str, other: str, first: _Errors, second: _Errors, ratio: float
) -> list[Row]:
    """Return the corrected t of a pair, by their errors, none with a single seed.

    It is over the MAE of `family` less that of `other`.
    """
    from xai_epf.passes import accuracy
    from xai_epf.passes.measures.parameters import ROPE
    from xai_epf.passes.measures.seeds import has_spread

    seeds = common_seeds(first, second)
    if not has_spread(seeds):
        return []
    maes = np.array(
        [[accuracy.mae(errors[seed]) for seed in seeds] for errors in (first, second)]
    )
    found = _corrected_t_test(maes[0] - maes[1], ratio, ROPE * maes.mean())
    return [
        row(name, family, value, UNITLESS, other_family=other, rank=0)
        for name, value in found.items()
    ]


def _corrected_t_test(
    differences: np.ndarray, ratio: float, rope: float
) -> dict[str, float]:
    """Return the corrected t of some MAE differences, and its Bayesian form.

    `differences` are those of each seed, `ratio` the test weeks over those of training
    and of validation, and `rope` half the region of equivalence. The variance is the
    sample one times 1/n plus `ratio` (Nadeau and Bengio, 2003), and the posterior, a t
    of n - 1 degrees centred on the mean with that scale (Benavoli et al., 2017). It
    returns the statistic, the two-tailed p-value and the probability of the posterior
    below -`rope`, between -`rope` and `rope` and above `rope`; differences all equal
    have no dispersion, and return it all NaN.
    """
    import math

    n = len(differences)
    scale = math.sqrt((1 / n + ratio) * np.var(differences, ddof=1))
    if scale == 0:
        return dict.fromkeys(
            ("t_test", "t_statistic", "t_left", "t_rope", "t_right"), math.nan
        )
    mean = float(np.mean(differences))
    statistic = mean / scale
    return {
        "t_test": float(2 * scipy.t_tail(abs(statistic), n - 1)),
        "t_statistic": statistic,
        "t_left": float(scipy.t_cdf(-rope, n - 1, mean, scale)),
        "t_rope": float(
            scipy.t_cdf(rope, n - 1, mean, scale)
            - scipy.t_cdf(-rope, n - 1, mean, scale)
        ),
        "t_right": float(scipy.t_tail(rope, n - 1, mean, scale)),
    }
