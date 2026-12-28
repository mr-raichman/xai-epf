"""The statistical functions the measures use: the distributions and ranks of SciPy."""

import numpy as np
from scipy import stats


def rank_correlations(table: np.ndarray) -> np.ndarray:
    found = stats.spearmanr(table, axis=1).statistic
    # Of two rows, SciPy gives their one correlation and not the matrix that holds it.
    return np.array([[1, found], [found, 1]]) if np.isscalar(found) else found


def rank_correlation(one: np.ndarray, other: np.ndarray) -> float:
    return stats.spearmanr(one, other).statistic


def ranks(values: np.ndarray) -> np.ndarray:
    """Give a tie the mean of the ranks it holds."""
    return stats.rankdata(values, axis=1)


def chi_square_tail(statistic: float, degrees: int) -> float:
    return stats.chi2.sf(statistic, degrees)


def normal_cdf(values: np.ndarray) -> np.ndarray:
    # Of an array of no dimension, SciPy gives a number and not an array.
    return np.asarray(stats.norm.cdf(values))


def t_cdf(value: float, degrees: int, centre: float = 0.0, scale: float = 1.0) -> float:
    return stats.t(degrees, loc=centre, scale=scale).cdf(value)


def t_tail(
    value: float, degrees: int, centre: float = 0.0, scale: float = 1.0
) -> float:
    return stats.t(degrees, loc=centre, scale=scale).sf(value)
