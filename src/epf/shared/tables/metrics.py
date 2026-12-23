"""The metrics of Part I, from the scores and the forecasts of the fitted models."""

import math

import numpy as np

from epf.outside import scipy
from epf.parameters import DEVELOPMENT
from epf.shared.calendar.days_per_week import DAYS_PER_WEEK
from epf.shared.units import PRICE_UNITS, UNITLESS

# The main metrics of Part I.
_MAIN = ("r2", "mae", "rmae")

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


def part_i_main(scores, denominator, complete):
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
    from epf.shared.tables.sample_spread import sample_spread

    base = scores.get(denominator, {})
    found = {name: {family: {} for family in scores} for name in _MAIN}
    for family, fits in scores.items():
        for (seed, rank), scored in fits.items():
            found["r2"][family][seed, rank] = scored["r2"]
            found["mae"][family][seed, rank] = scored["mae"]
            if (seed, 0) in base:
                found["rmae"][family][seed, rank] = scored["mae"] / base[seed, 0]["mae"]
    rows = []
    for name, by_family in found.items():
        for family, values in by_family.items():
            rows += [
                {
                    "measure": name,
                    "family": family,
                    **({"other_family": denominator} if name == "rmae" else {}),
                    "seed": seed,
                    "rank": rank,
                    "value": value,
                    "unit": _UNITS[name],
                }
                for (seed, rank), value in values.items()
            ]
    for name, by_family in found.items():
        for family in by_family:
            seeds = sorted({seed for seed, _ in scores[family]})
            if family not in complete or any(
                (seed, 0) not in by_family[family] for seed in seeds
            ):
                continue
            best = [by_family[family][seed, 0] for seed in seeds]
            for summary, value in (
                ("mean", float(np.mean(best))),
                ("std", sample_spread(best)),
            ):
                rows.append(
                    {
                        "measure": f"{name}_{summary}",
                        "family": family,
                        **({"other_family": denominator} if name == "rmae" else {}),
                        "rank": 0,
                        "value": value,
                        "unit": _UNITS[name],
                    }
                )
    return rows


def _daily_errors(seeds):
    """Return the mean error of each day, from the first to the last test day.

    `seeds` gives, in order of seed, the test days and the errors `(days, 24)` of the
    best configuration of a family. Each day takes the error of the first seed that
    tests it, and a day that none tests is `NaN`.
    """
    found = {}
    for days, errors in seeds:
        for day, mean in zip(days, errors.mean(axis=1), strict=True):
            found.setdefault(day, mean)
    span = np.arange(min(found), max(found) + np.timedelta64(1, "D"))
    return np.array([found.get(day, np.nan) for day in span])


def _ljung_box(series, lags=_LAGS):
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


def _spearman_by_day(actual, predicted):
    """Return the Spearman correlation of each day between the price and the prediction.

    With the mean ranks of ties, as `scipy.stats.spearmanr`.
    """
    ranks = [scipy.ranks(values) for values in (actual, predicted)]
    ranks = [one - one.mean(axis=1, keepdims=True) for one in ranks]
    return (ranks[0] * ranks[1]).sum(axis=1) / np.sqrt(
        (ranks[0] ** 2).sum(axis=1) * (ranks[1] ** 2).sum(axis=1)
    )


def _extremes(actual, predicted):
    """Return how far off each day's predicted extremes are, in hours and in price.

    For the minimum and the maximum, summed: the hours, from that of the predicted one
    to the nearest of those of the actual one, which can be at more than one hour; and
    the price, the actual at the hour of the predicted one minus the actual at its own,
    in absolute value. A tied predicted one takes the first hour.
    """
    hours = np.arange(actual.shape[1])
    rows = np.arange(len(actual))
    distance = price = 0
    for real, forecast in (
        (actual.min(axis=1), predicted.argmin(axis=1)),
        (actual.max(axis=1), predicted.argmax(axis=1)),
    ):
        tied = actual == real[:, None]
        distance = distance + np.where(
            tied, np.abs(hours - forecast[:, None]), np.inf
        ).min(axis=1)
        price = price + np.abs(real - actual[rows, forecast])
    return distance, price


def _one_seed(days, actual, predicted):
    """Return the secondary metrics of a family at a seed, made of it alone.

    `days` are the test days, and `actual` and `predicted` the price and the prediction
    of each one, `(days, 24)`. The error is the price minus the prediction. The WMAE
    averages the weeks from Tuesday to Monday since `DEVELOPMENT[0]`. The Cov-e is NaN
    if the matrix of the errors has no positive determinant.
    """
    error = actual - predicted
    absolute = np.abs(error)
    weeks = (days - np.datetime64(DEVELOPMENT[0], "D")).astype(int) // DAYS_PER_WEEK
    sign, logdet = np.linalg.slogdet(error.T @ error / len(error))
    distance, price = _extremes(actual, predicted)
    return {
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mse": float(np.mean(error**2)),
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


def _r2(actual, predicted):
    """Return the R² of the rows, over their own mean."""
    spread = np.sum((actual - np.mean(actual)) ** 2)
    return float(1 - np.sum((actual - predicted) ** 2) / spread)


def _mae(fit):
    """Return the MAE of the best configuration of a seed, from `part_i_secondary`."""
    return float(np.abs(fit["actual"] - fit["predicted"]).mean())


def _years(days):
    """Return the year of each day."""
    return days.astype("datetime64[Y]").astype(int) + 1970


def _binned(error, base, bins, keys):
    """Return the rMAE of each key of `keys`: the MAE of the rows of equal `bins`.

    `error` and `base` are the errors of the family and of the copy on the same rows. A
    key with no row is NaN.
    """
    return {
        key: float(np.abs(error[bins == key]).mean() / np.abs(base[bins == key]).mean())
        if np.any(bins == key)
        else math.nan
        for key in keys
    }


def _deciles(best):
    """Return the limits of the ten parts of the price of all the seeds' test days.

    `best` is as in `part_i_secondary`; each day and hour counts there once.
    """
    days, prices = [], []
    for fits in best.values():
        for fit in fits.values():
            days.append(fit["days"])
            prices.append(fit["actual"])
    _, first = np.unique(np.concatenate(days), return_index=True)
    return np.quantile(np.concatenate(prices)[first], _DECILES)


def part_i_secondary(best, roles):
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
    from epf.shared.calendar.hours_per_day import HOURS_PER_DAY

    main = next(
        (family for family in best if roles[family].get("denominator") == "main"), None
    )
    secondary = [
        family for family in best if roles[family].get("denominator") == "secondary"
    ]
    pool = [
        family
        for family in best
        if roles[family].get("interpreted") or roles[family].get("benchmark")
    ]
    edges = _deciles(best)
    rows = []

    def add(measure, family, value, **keys):
        rows.append(
            {"measure": measure, "family": family, **keys, "value": value}
            | {"unit": _UNITS[measure]}
        )

    for family, fits in best.items():
        years = sorted(
            {int(year) for fit in fits.values() for year in _years(fit["days"])}
        )
        # Each cut of the rMAE: the key the bin goes in and the bins.
        cuts = {
            "rmae": ("hour", range(HOURS_PER_DAY)),
            "rmae_year": ("subject", years),
            "rmae_decile": ("subject", range(1, len(_DECILES))),
        }
        found = {measure: [] for measure in cuts}
        deviations = []
        for seed, fit in fits.items():
            seeded = {"seed": seed, "rank": 0}
            error = fit["actual"] - fit["predicted"]
            for name, value in _one_seed(
                fit["days"], fit["actual"], fit["predicted"]
            ).items():
                add(name, family, value, **seeded)
            for other in secondary:
                if seed in best[other]:
                    ratio = _mae(fit) / _mae(best[other][seed])
                    add("rmae", family, ratio, other_family=other, **seeded)
            present = [other for other in pool if seed in best[other]]
            if present:
                # Ziel and Weron (2018).
                deviations.append(
                    _mae(fit) / min(_mae(best[other][seed]) for other in present) - 1
                )
                add("deviation_from_best", family, deviations[-1], **seeded)
            for hour in range(HOURS_PER_DAY):
                hourly = fit["actual"][:, hour], fit["predicted"][:, hour]
                add(
                    "mae",
                    family,
                    float(np.abs(error[:, hour]).mean()),
                    hour=hour,
                    **seeded,
                )
                add("r2", family, _r2(*hourly), hour=hour, **seeded)
            if main is None or seed not in best[main]:
                continue
            copy = best[main][seed]
            if not np.array_equal(fit["days"], copy["days"]):
                raise ValueError(
                    f"{family} and {main} do not have the same test days at seed {seed}"
                )
            # Hyndman and Koehler (2006), and the RMSSE of Hyndman and Athanasopoulos
            # (2021).
            scaled = {
                "mase": _mae(fit) / copy["training_mae"],
                "rmsse": float(np.sqrt(np.mean(error**2) / copy["training_mse"])),
            }
            for name, value in scaled.items():
                add(name, family, value, other_family=main, **seeded)
            bins = {
                "rmae": np.broadcast_to(np.arange(HOURS_PER_DAY), error.shape),
                "rmae_year": np.broadcast_to(_years(fit["days"])[:, None], error.shape),
                "rmae_decile": np.clip(
                    np.searchsorted(edges, fit["actual"], side="right"),
                    1,
                    len(_DECILES) - 1,
                ),
            }
            base = copy["actual"] - copy["predicted"]
            for measure, (key, keys) in cuts.items():
                found[measure].append(_binned(error, base, bins[measure], keys))
                for one, value in found[measure][-1].items():
                    shown = {key: one if key == "hour" else str(one)}
                    add(measure, family, value, other_family=main, **seeded, **shown)
        if deviations:
            add("deviation_from_best_mean", family, float(np.mean(deviations)), rank=0)
        for measure, (key, keys) in cuts.items():
            for one in keys if found[measure] else ():
                values = [
                    by_seed[one]
                    for by_seed in found[measure]
                    if not math.isnan(by_seed[one])
                ]
                mean = float(np.mean(values)) if values else math.nan
                shown = {key: one if key == "hour" else str(one)}
                add(measure, family, mean, other_family=main, rank=0, **shown)
        if roles[family].get("ljung_box_tested"):
            errors = {
                seed: (fit["days"], fit["actual"] - fit["predicted"])
                for seed, fit in fits.items()
            }
            # The series stitched from all the seeds, and that of each one.
            series = {None: _daily_errors(errors.values())} | {
                seed: _daily_errors([one]) for seed, one in errors.items()
            }
            for seed, one in series.items():
                statistic, value, correlations = _ljung_box(one)
                keys = {"rank": 0} | ({} if seed is None else {"seed": seed})
                add("ljung_box_q", family, float(statistic), **keys)
                add("ljung_box_p", family, float(value), **keys)
                add("ljung_box_days", family, int((~np.isnan(one)).sum()), **keys)
                if seed is None:
                    for lag, correlation in enumerate(correlations, start=1):
                        add(
                            "autocorrelation",
                            family,
                            float(correlation),
                            subject=str(lag),
                            **keys,
                        )
    for decile, top in enumerate(edges[1:], start=1):
        add("price_decile_top", None, float(top), subject=str(decile))
    return rows


def _diebold_mariano(first, second):
    """Return the Diebold-Mariano p-value that `second` is more accurate than `first`.

    `first` and `second` are the errors of the two predictions, `(days, 24)`. As the
    `DM` of Lago et al. (2021): the absolute loss, the variance of the differences
    without correcting and a single tail. It returns that of the multivariate test, over
    the mean of each day, and those of the univariate one at each hour.
    """
    differences = np.abs(first) - np.abs(second)

    def tested(found):
        statistic = found.mean(axis=0) / np.sqrt(found.var(axis=0) / len(found))
        return 1 - scipy.normal_cdf(statistic)

    return float(tested(differences.mean(axis=1))), tested(differences)


def _corrected_t_test(differences, ratio, rope):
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


def _weeks(days):
    """Return how many weeks some days touch, those the partition deals out."""
    start = np.datetime64(DEVELOPMENT[0], "D")
    return len(np.unique((days - start).astype(int) // DAYS_PER_WEEK))


def part_i_tests(best):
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
    from epf.shared.tables.has_spread import has_spread

    rows = []

    def add(measure, family, other, value, **keys):
        rows.append(
            {"measure": measure, "family": family, "other_family": other}
            | keys
            | {"rank": 0, "value": value, "unit": _UNITS[measure]}
        )

    errors = {
        family: {seed: fit["actual"] - fit["predicted"] for seed, fit in fits.items()}
        for family, fits in best.items()
    }
    for family, fits in errors.items():
        for other, others in errors.items():
            if other == family:
                continue
            for seed in fits.keys() & others.keys():
                day, hours = _diebold_mariano(fits[seed], others[seed])
                add("dm_day", family, other, day, seed=seed)
                for hour, value in enumerate(hours):
                    add("dm_hour", family, other, float(value), seed=seed, hour=hour)
    pairs = [
        (family, other)
        for number, family in enumerate(errors)
        for other in list(errors)[number + 1 :]
    ]
    for family, other in pairs:
        for seed in errors[family].keys() & errors[other].keys():
            daily = [errors[name][seed].mean(axis=1) for name in (family, other)]
            correlation = float(np.corrcoef(*daily)[0, 1])
            add("error_correlation", family, other, correlation, seed=seed)
    ratios = {
        _weeks(fit["days"])
        / (_weeks(fit["days_training"]) + _weeks(fit["days_validation"]))
        for fits in best.values()
        for fit in fits.values()
    }
    if len(ratios) > 1:
        raise ValueError(f"the seeds have {len(ratios)} ratios of weeks")
    (ratio,) = ratios
    for family, other in pairs:
        seeds = sorted(errors[family].keys() & errors[other].keys())
        if not has_spread(seeds):
            continue
        maes = np.array(
            [
                [np.abs(errors[name][seed]).mean() for seed in seeds]
                for name in (family, other)
            ]
        )
        found = _corrected_t_test(maes[0] - maes[1], ratio, _ROPE * maes.mean())
        for name, value in found.items():
            add(name, family, other, value)
    return rows
