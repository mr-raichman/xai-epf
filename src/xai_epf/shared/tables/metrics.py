"""The metrics of Part I, from the scores and the forecasts of the fitted models."""

import math
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from xai_epf.outside import scipy
from xai_epf.shared import accuracy
from xai_epf.shared.calendar.days_per_week import DAYS_PER_WEEK
from xai_epf.shared.calendar.hours_per_day import HOURS_PER_DAY
from xai_epf.shared.tables import rows
from xai_epf.shared.tables.common_seeds import common_seeds
from xai_epf.shared.tables.dividing import dividing
from xai_epf.shared.tables.rows import Row
from xai_epf.shared.units import PRICE_UNITS, UNITLESS

# The units of each metric, and of each number made of it.
_UNITS = {
    "r2": UNITLESS,
    "mae": PRICE_UNITS,
    "rmae": UNITLESS,
    "rmse": PRICE_UNITS,
    "mse": "(EUR/MWh)²",
    "mdae": PRICE_UNITS,
    "mean_error": PRICE_UNITS,
    "wape": UNITLESS,
    "corr": UNITLESS,
    "mase": UNITLESS,
    "rmsse": UNITLESS,
    "wmae": UNITLESS,
    "deviation_from_best": UNITLESS,
    "deviation_from_best_mean": UNITLESS,
    # The logarithm of the determinant of a 24 by 24 matrix in (EUR/MWh)².
    "cov_e": "log (EUR/MWh)⁴⁸",
    "corr_f": UNITLESS,
    "mhd": "hores",
    "mpd": PRICE_UNITS,
    "rmae_year": UNITLESS,
    "rmae_decile": UNITLESS,
    "price_decile_top": PRICE_UNITS,
    "ljung_box_q": UNITLESS,
    "ljung_box_p": UNITLESS,
    "ljung_box_days": "dies",
    "autocorrelation": UNITLESS,
    "dm_day": UNITLESS,
    "dm_hour": UNITLESS,
    "error_correlation": UNITLESS,
    "t_test": UNITLESS,
    "t_statistic": UNITLESS,
    "t_left": UNITLESS,
    "t_rope": UNITLESS,
    "t_right": UNITLESS,
}

# Lags of the Ljung-Box test, twice the weekly period, as Hyndman and Athanasopoulos
# (2021) advise for a seasonal series.
_LAGS = 2 * DAYS_PER_WEEK

# The limits of the ten parts of the price.
_DECILES = np.linspace(0, 1, 11)

# Half the region of equivalence of the Bayesian t, as a share of the mean MAE of the
# pair over the seeds: the 1 % that Benavoli et al. (2017) take for accuracy.
_ROPE = 0.01


def _row(
    measure: str, family: str | None, value: float, **keys: str | float | None
) -> Row:
    """Return the row of a metric of a family, in the metric's units."""
    return rows.row(measure, family, value, _UNITS[measure], **keys)


def part_i_main(
    scores: dict[str, dict[tuple[int, int], dict[str, float]]],
    denominator: str | None,
    complete: list[str],
) -> list[Row]:
    """Return the rows of the main metrics of Part I, in the file's order.

    `scores` gives the R² and the MAE of each fitted model, `{"r2": ..., "mae": ...}`,
    by family, in the families' order, and by `(seed, configuration)`; `denominator`,
    the family that divides the rMAE, or `None` if the pass has none; and `complete`,
    the complete families. The rMAE of a model is its MAE over that of the best
    configuration of `denominator` at the same seed, and without it, it has none. Each
    complete family is summarised by the mean and the sample deviation of each metric
    over the best configuration of each seed, and a metric some seed lacks is not
    summarised. Each row is a dictionary with the keys that apply to it.
    """
    base = {} if denominator is None else scores.get(denominator, {})
    found = {
        name: {
            family: {key: scored[name] for key, scored in fits.items()}
            for family, fits in scores.items()
        }
        for name in ("r2", "mae")
    }
    found["rmae"] = {
        family: {
            (seed, rank): value / base[seed, 0]["mae"]
            for (seed, rank), value in maes.items()
            if (seed, 0) in base
        }
        for family, maes in found["mae"].items()
    }
    # The family that divides, of the one metric that has it.
    over = {"rmae": {"other_family": denominator}}
    return [
        _row(name, family, value, seed=seed, rank=rank, **over.get(name, {}))
        for name, by_family in found.items()
        for family, values in by_family.items()
        for (seed, rank), value in values.items()
    ] + [
        one
        for name, by_family in found.items()
        for family, values in by_family.items()
        if family in complete
        for one in _summary(name, family, values, scores[family], **over.get(name, {}))
    ]


def _summary(
    name: str,
    family: str,
    values: dict[tuple[int, int], float],
    scored: dict[tuple[int, int], dict[str, float]],
    **keys: str | None,
) -> list[Row]:
    """Return the rows of a metric of a family over its seeds, none if one lacks it.

    `values` gives the metric of each fitted model, and `scored`, by the same keys, all
    those of the family.
    """
    seeds = sorted({seed for seed, _ in scored})
    if any((seed, 0) not in values for seed in seeds):
        return []
    best = [values[seed, 0] for seed in seeds]
    return rows.over_seeds(name, family, best, _UNITS[name], rank=0, **keys)


def _daily_errors(seeds: Iterable[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Return the mean error of each day, from the first to the last test day.

    `seeds` gives, in order of seed, the test days and the errors `(days, 24)` of the
    best configuration of a family. Each day takes the error of the first seed that
    tests it, and a day that none tests is `NaN`.
    """
    found = {}
    for days, errors in seeds:
        found = dict(zip(days, errors.mean(axis=1), strict=True)) | found
    span = np.arange(min(found), max(found) + np.timedelta64(1, "D"))
    return np.array([found.get(day, np.nan) for day in span])


def _ljung_box(
    series: np.ndarray, lags: int = _LAGS
) -> tuple[float, float, np.ndarray]:
    """Return the Ljung-Box Q, its p-value and the autocorrelations of a series.

    As R's `Box.test`, with the empty days passed to `acf`; with no empty day it is the
    usual estimator. The p-value is that of a chi-square of `lags` degrees, subtracting
    none, because the errors are out of sample.
    """
    x = np.asarray(series, dtype=float) - np.nanmean(series)
    present = int((~np.isnan(x)).sum())
    covariances = []
    for lag in range(lags + 1):
        products = x[lag:] * x[: len(x) - lag]
        pairs = ~np.isnan(products)
        # Over the pairs plus the lag, as R's `acf`, which with no empty day is the
        # length of the series.
        covariances.append(products[pairs].sum() / (pairs.sum() + lag))
    correlations = np.clip(np.array(covariances[1:]) / covariances[0], -1, 1)
    statistic = (
        present
        * (present + 2)
        * np.sum(correlations**2 / (present - np.arange(1, lags + 1)))
    )
    return statistic, scipy.chi_square_tail(statistic, lags), correlations


def _spearman_by_day(actual: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """Return the Spearman correlation of each day between the price and the prediction.

    With the mean ranks of ties, as `scipy.stats.spearmanr`.
    """
    ranks = [scipy.ranks(values) for values in (actual, predicted)]
    ranks = [one - one.mean(axis=1, keepdims=True) for one in ranks]
    return (ranks[0] * ranks[1]).sum(axis=1) / np.sqrt(
        (ranks[0] ** 2).sum(axis=1) * (ranks[1] ** 2).sum(axis=1)
    )


def _extremes(
    actual: np.ndarray, predicted: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return how far off each day's predicted extremes are, in hours and in price.

    For the minimum and the maximum, summed: the hours, from that of the predicted one
    to the nearest of those of the actual one, which can be at more than one hour; and
    the price, the actual at the hour of the predicted one minus the actual at its own,
    in absolute value. A tied predicted one takes the first hour.
    """
    hours = np.arange(actual.shape[1])
    days = np.arange(len(actual))
    distance = price = np.zeros(len(actual))
    for real, forecast in (
        (actual.min(axis=1), predicted.argmin(axis=1)),
        (actual.max(axis=1), predicted.argmax(axis=1)),
    ):
        tied = actual == real[:, None]
        distance = distance + np.where(
            tied, np.abs(hours - forecast[:, None]), np.inf
        ).min(axis=1)
        price = price + np.abs(real - actual[days, forecast])
    return distance, price


def _weeks(days: np.ndarray) -> np.ndarray:
    """Return the week of each day, from Tuesday to Monday since `DEVELOPMENT[0]`.

    They are those the partition deals out.
    """
    from xai_epf.parameters import DEVELOPMENT

    return (days - np.datetime64(DEVELOPMENT[0], "D")).astype(int) // DAYS_PER_WEEK


def _one_seed(
    days: np.ndarray, actual: np.ndarray, predicted: np.ndarray
) -> dict[str, float]:
    """Return the secondary metrics of a family at a seed, made of it alone.

    `days` are the test days, and `actual` and `predicted` the price and the prediction
    of each one, `(days, 24)`. The error is the price minus the prediction. The WMAE
    averages the weeks of `_weeks`. The Cov-e is NaN if the matrix of the errors has no
    positive determinant.
    """
    error = actual - predicted
    absolute = np.abs(error)
    weeks = _weeks(days)
    mse = accuracy.mse(error)
    sign, logdet = np.linalg.slogdet(error.T @ error / len(error))
    distance, price = _extremes(actual, predicted)
    return {
        "rmse": math.sqrt(mse),
        "mse": mse,
        "mdae": float(np.median(absolute)),
        "mean_error": float(np.mean(error)),
        "wape": float(absolute.sum() / np.abs(actual).sum()),
        # Hewamalage, Ackermann and Bergmeir (2022).
        "corr": float(np.corrcoef(actual.ravel(), predicted.ravel())[0, 1]),
        # Uniejewski et al. (2016).
        "wmae": float(
            np.mean(
                [
                    absolute[weeks == week].mean() / actual[weeks == week].mean()
                    for week in np.unique(weeks)
                ]
            )
        ),
        # The four of Maciejowska, Lipiecki and Uniejewski (2026).
        "cov_e": float(logdet) if sign > 0 else math.nan,
        "corr_f": float(np.mean(_spearman_by_day(actual, predicted))),
        "mhd": float(np.mean(distance)),
        "mpd": float(np.mean(price)),
    }


def _error(fit: dict[str, Any]) -> np.ndarray:
    """Return the errors of the best configuration of a seed, `(days, 24)`."""
    return fit["actual"] - fit["predicted"]


def _mae(fit: dict[str, Any]) -> float:
    """Return the MAE of the best configuration of a seed, from `part_i_secondary`."""
    return accuracy.mae(_error(fit))


def _years(days: np.ndarray) -> np.ndarray:
    """Return the year of each day."""
    return days.astype("datetime64[Y]").astype(int) + 1970


def _binned(
    error: np.ndarray, base: np.ndarray, bins: np.ndarray, keys: Iterable[int]
) -> dict[int, float]:
    """Return the rMAE of each key of `keys`: the MAE of the rows of equal `bins`.

    `error` and `base` are the errors of the family and of the copy on the same rows. A
    key with no row is NaN.
    """
    return {
        key: accuracy.mae(error[bins == key]) / accuracy.mae(base[bins == key])
        if np.any(bins == key)
        else math.nan
        for key in keys
    }


def _deciles(best: dict[str, dict[int, dict[str, Any]]]) -> np.ndarray:
    """Return the limits of the ten parts of the price of all the seeds' test days.

    `best` is as in `part_i_secondary`; each day and hour counts there once.
    """
    every = [fit for fits in best.values() for fit in fits.values()]
    _, first = np.unique(
        np.concatenate([fit["days"] for fit in every]), return_index=True
    )
    return np.quantile(
        np.concatenate([fit["actual"] for fit in every])[first], _DECILES
    )


def _cuts(fits: dict[int, dict[str, Any]]) -> dict[str, tuple[str, Sequence[int]]]:
    """Return each cut of the rMAE of a family: the key its bins go in, and the bins."""
    years = {int(year) for fit in fits.values() for year in _years(fit["days"])}
    return {
        "rmae": ("hour", range(HOURS_PER_DAY)),
        "rmae_year": ("subject", sorted(years)),
        "rmae_decile": ("subject", range(1, len(_DECILES))),
    }


def _bins(fit: dict[str, Any], edges: np.ndarray) -> dict[str, np.ndarray]:
    """Return the bin of each row of a seed in each cut of `_cuts`, `(days, 24)`.

    `edges` are the limits of the deciles.
    """
    shape = fit["actual"].shape
    return {
        "rmae": np.broadcast_to(np.arange(HOURS_PER_DAY), shape),
        "rmae_year": np.broadcast_to(_years(fit["days"])[:, None], shape),
        "rmae_decile": np.clip(
            np.searchsorted(edges, fit["actual"], side="right"), 1, len(_DECILES) - 1
        ),
    }


def _cut_row(
    measure: str,
    family: str,
    value: float,
    key: str,
    one: int,
    **keys: str | float | None,
) -> Row:
    """Return the row of the rMAE of a bin, `one`, which goes in the key `key`."""
    shown = {key: one if key == "hour" else str(one)}
    return _row(measure, family, value, rank=0, **keys, **shown)


def _against_copy(
    family: str,
    main: str | None,
    seed: int,
    fit: dict[str, Any],
    copy: dict[str, Any],
    cut: dict[str, tuple[str, dict[int, float]]],
) -> list[Row]:
    """Return the rows of a seed against the main copy, of `main` at the same seed.

    `cut` gives, by cut, the key and the rMAE of each of its bins, from `_binned`.
    """
    keys = {"other_family": main, "seed": seed}
    # Hyndman and Koehler (2006), and the RMSSE of Hyndman and Athanasopoulos (2021).
    mase = _mae(fit) / copy["training_mae"]
    rmsse = float(np.sqrt(accuracy.mse(_error(fit)) / copy["training_mse"]))
    return [
        _row("mase", family, mase, rank=0, **keys),
        _row("rmsse", family, rmsse, rank=0, **keys),
    ] + [
        _cut_row(measure, family, value, key, one, **keys)
        for measure, (key, values) in cut.items()
        for one, value in values.items()
    ]


def _mean_ratio(values: Iterable[float]) -> float:
    """Return the mean of the rMAE of a bin over the seeds that have rows in it."""
    present = [value for value in values if not math.isnan(value)]
    return float(np.mean(present)) if present else math.nan


def _whole(
    family: str, seed: int, fit: dict[str, Any], copies: dict[str, dict[str, Any]]
) -> list[Row]:
    """Return the rows of `_one_seed` of a seed, and its rMAE over each secondary copy.

    `copies` gives, by family, the same seed of each one.
    """
    keys = {"seed": seed, "rank": 0}
    found = _one_seed(fit["days"], fit["actual"], fit["predicted"])
    return [_row(name, family, value, **keys) for name, value in found.items()] + [
        _row("rmae", family, _mae(fit) / _mae(copy), other_family=other, **keys)
        for other, copy in copies.items()
    ]


def _by_hour(family: str, seed: int, fit: dict[str, Any]) -> list[Row]:
    """Return the rows of the MAE and the R² of a seed at each hour."""
    error, actual = _error(fit), fit["actual"]
    return [
        _row(name, family, value, hour=hour, seed=seed, rank=0)
        for hour in range(HOURS_PER_DAY)
        for name, value in (
            ("mae", accuracy.mae(error[:, hour])),
            ("r2", accuracy.r2(error[:, hour], actual[:, hour])),
        )
    ]


def _tested(family: str, seed: int | None, series: np.ndarray) -> list[Row]:
    """Return the rows of the Ljung-Box test of the daily errors of a family, `series`.

    They are those of a seed, or, with `None`, those stitched from all of them, of which
    it also returns the autocorrelation at each lag.
    """
    statistic, value, correlations = _ljung_box(series)
    keys = {"rank": 0} | ({} if seed is None else {"seed": seed})
    days = int((~np.isnan(series)).sum())
    return [
        _row("ljung_box_q", family, float(statistic), **keys),
        _row("ljung_box_p", family, float(value), **keys),
        _row("ljung_box_days", family, days, **keys),
    ] + [
        _row("autocorrelation", family, float(correlation), subject=str(lag), **keys)
        for lag, correlation in enumerate(correlations, start=1)
        if seed is None
    ]


def _ljung_box_rows(family: str, fits: dict[int, dict[str, Any]]) -> list[Row]:
    """Return the rows of `_tested` of the errors of all the seeds and of each one."""
    errors = {seed: (fit["days"], _error(fit)) for seed, fit in fits.items()}
    series = {None: _daily_errors(errors.values())} | {
        seed: _daily_errors([one]) for seed, one in errors.items()
    }
    return [one for seed in series for one in _tested(family, seed, series[seed])]


def part_i_secondary(
    best: dict[str, dict[int, dict[str, Any]]], roles: dict[str, dict[str, Any]]
) -> list[Row]:
    """Return the rows of the secondary metrics of Part I.

    `best` gives, by family, in the families' order, and by seed, the best
    configuration: the test days, `days`, the price and the prediction of each one,
    `actual` and `predicted`, `(days, 24)`, and of the one that has them, the MAE and
    the MSE of the copy in training, `training_mae` and `training_mse`. `roles` is the
    record of each family. The rMAE by hour, by year and by price decile has, besides
    each seed, the mean of the seeds that have rows in the bin, and a bin with no row is
    NaN. Each row is a dictionary with the keys that apply to it. It fails if a family
    and the copy that divides it do not have the same test days at a seed.
    """
    main = next(iter(dividing(best, roles, "main")), None)
    edges = _deciles(best)
    found = [
        one
        for family, fits in best.items()
        for one in _of_family(family, best, roles, main, edges)
        + (
            _ljung_box_rows(family, fits)
            if roles[family].get("ljung_box_tested")
            else []
        )
    ]
    return found + [
        _row("price_decile_top", None, float(top), subject=str(decile))
        for decile, top in enumerate(edges[1:], start=1)
    ]


def _of_family(
    family: str,
    best: dict[str, dict[int, dict[str, Any]]],
    roles: dict[str, dict[str, Any]],
    main: str | None,
    edges: np.ndarray,
) -> list[Row]:
    """Return the secondary metrics of a family but the Ljung-Box test's.

    `best` and `roles` are as in `part_i_secondary`, `main` is the family that divides
    the rMAE, or `None`, and `edges`, the limits of the deciles.
    """
    fits = best[family]
    secondary = dividing(best, roles, "secondary")
    deviations = _deviations(fits, best, roles)
    main_fits = {} if main is None else best[main]
    copies = {seed: main_fits[seed] for seed in fits if seed in main_fits}
    cuts = _cuts(fits)
    cut = {
        seed: _cut(family, main, seed, fits[seed], copy, cuts, edges)
        for seed, copy in copies.items()
    }
    found = []
    for seed, fit in fits.items():
        found += _whole(family, seed, fit, _at(best, secondary, seed))
        if seed in deviations:
            value = deviations[seed]
            found.append(_row("deviation_from_best", family, value, seed=seed, rank=0))
        found += _by_hour(family, seed, fit)
        if seed in copies:
            found += _against_copy(family, main, seed, fit, copies[seed], cut[seed])
    if deviations:
        mean = float(np.mean(list(deviations.values())))
        found.append(_row("deviation_from_best_mean", family, mean, rank=0))
    if not cut:
        return found
    return found + [
        _cut_row(
            measure,
            family,
            _mean_ratio([by_cut[measure][1][one] for by_cut in cut.values()]),
            key,
            one,
            other_family=main,
        )
        for measure, (key, keys) in cuts.items()
        for one in keys
    ]


def _at(
    best: dict[str, dict[int, dict[str, Any]]], named: list[str], seed: int
) -> dict[str, dict[str, Any]]:
    """Return the best configuration of a seed of each family of `named` that has it."""
    return {name: best[name][seed] for name in named if seed in best[name]}


def _deviations(
    fits: dict[int, dict[str, Any]],
    best: dict[str, dict[int, dict[str, Any]]],
    roles: dict[str, dict[str, Any]],
) -> dict[int, float]:
    """Return how much above the best MAE of its seed that of each seed is, as a share.

    The best is that of the interpreted families and of the comparison benchmarks, as
    in Ziel and Weron (2018); a seed none of them has is left out.
    """
    pool = [
        family
        for family in best
        if any(roles[family].get(role) for role in ("interpreted", "benchmark"))
    ]
    others = {seed: _at(best, pool, seed) for seed in fits}
    return {
        seed: _mae(fit) / min(map(_mae, others[seed].values())) - 1
        for seed, fit in fits.items()
        if others[seed]
    }


def _cut(
    family: str,
    main: str | None,
    seed: int,
    fit: dict[str, Any],
    copy: dict[str, Any],
    cuts: dict[str, tuple[str, Sequence[int]]],
    edges: np.ndarray,
) -> dict[str, tuple[str, dict[int, float]]]:
    """Return, by cut of `cuts`, its key and the rMAE of each bin at a seed.

    It is over the `copy` of the family `main` at the same seed, and fails if the two do
    not have the same test days.
    """
    if not np.array_equal(fit["days"], copy["days"]):
        raise ValueError(
            f"{family} and {main} do not have the same test days at seed {seed}"
        )
    bins = _bins(fit, edges)
    return {
        measure: (key, _binned(_error(fit), _error(copy), bins[measure], keys))
        for measure, (key, keys) in cuts.items()
    }


def _diebold_mariano(first: np.ndarray, second: np.ndarray) -> tuple[float, np.ndarray]:
    """Return the Diebold-Mariano p-value that `second` is more accurate than `first`.

    `first` and `second` are the errors of the two predictions, `(days, 24)`. As the
    `DM` of Lago et al. (2021): the absolute loss, the variance of the differences
    without correcting and a single tail. It returns that of the multivariate test, over
    the mean of each day, and those of the univariate one at each hour.
    """
    differences = np.abs(first) - np.abs(second)
    return _one_tail(differences.mean(axis=1)).item(), _one_tail(differences)


def _one_tail(differences: np.ndarray) -> np.ndarray:
    """Return the p-value that some differences of loss, one a day, are positive."""
    variance = differences.var(axis=0) / len(differences)
    return 1 - scipy.normal_cdf(differences.mean(axis=0) / np.sqrt(variance))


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


def _ratio(fit: dict[str, Any]) -> float:
    """Return the test weeks of a seed over those of training and of validation."""
    test, *others = (
        len(np.unique(_weeks(fit[part])))
        for part in ("days", "days_training", "days_validation")
    )
    return test / sum(others)


def part_i_tests(best: dict[str, dict[int, dict[str, Any]]]) -> list[Row]:
    """Return the rows of the tests between families, secondary metrics of Part I.

    `best` is as in `part_i_secondary`, each seed also with the training and validation
    days, `days_training` and `days_validation`. At each seed and ordered pair, the
    Diebold-Mariano p-values that the second family is more accurate than the first, of
    the day and of each hour; at each seed and pair, once in the families' order, the
    Pearson correlation of their mean errors of each day; and, with more than one seed,
    the corrected t of each pair over the MAE of the first minus that of the second,
    with the region of equivalence of `_ROPE`. It fails if the seeds do not have the
    same weeks in each part.
    """
    import itertools

    errors = {
        family: {seed: _error(fit) for seed, fit in fits.items()}
        for family, fits in best.items()
    }
    ratios = {_ratio(fit) for fits in best.values() for fit in fits.values()}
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
            for one in _t_test_rows(family, other, errors, ratio)
        ]
    )


def _compared(
    errors: dict[str, dict[int, np.ndarray]], pairs: Iterable[tuple[str, str]]
) -> list[tuple[str, str, int, np.ndarray, np.ndarray]]:
    """Return each of `pairs` of families at each seed both have, with their errors.

    `errors` gives those of each family and seed. Each one is the two families, the seed
    and the errors of the one and of the other.
    """
    return [
        (family, other, seed, errors[family][seed], errors[other][seed])
        for family, other in pairs
        for seed in common_seeds(errors[family], errors[other])
    ]


def _diebold_mariano_rows(
    family: str, other: str, seed: int, first: np.ndarray, second: np.ndarray
) -> list[Row]:
    """Return the rows of the Diebold-Mariano tests of an ordered pair at a seed.

    `first` and `second` are the errors of `family` and of `other`.
    """
    keys = {"other_family": other, "seed": seed, "rank": 0}
    day, hours = _diebold_mariano(first, second)
    return [_row("dm_day", family, day, **keys)] + [
        _row("dm_hour", family, float(value), hour=hour, **keys)
        for hour, value in enumerate(hours)
    ]


def _correlation_row(
    family: str, other: str, seed: int, first: np.ndarray, second: np.ndarray
) -> Row:
    """Return the Pearson correlation of the mean errors of each day of a pair.

    `first` and `second` are the errors of `family` and of `other` at the seed.
    """
    found = float(np.corrcoef(first.mean(axis=1), second.mean(axis=1))[0, 1])
    return _row(
        "error_correlation", family, found, other_family=other, seed=seed, rank=0
    )


def _t_test_rows(
    family: str, other: str, errors: dict[str, dict[int, np.ndarray]], ratio: float
) -> list[Row]:
    """Return the rows of the corrected t of a pair, none with a single seed.

    `errors` gives those of each family and seed, and `ratio` is that of `_ratio`.
    """
    from xai_epf.shared.tables.has_spread import has_spread

    seeds = common_seeds(errors[family], errors[other])
    if not has_spread(seeds):
        return []
    maes = np.array(
        [
            [accuracy.mae(errors[name][seed]) for seed in seeds]
            for name in (family, other)
        ]
    )
    found = _corrected_t_test(maes[0] - maes[1], ratio, _ROPE * maes.mean())
    return [
        _row(name, family, value, other_family=other, rank=0)
        for name, value in found.items()
    ]
