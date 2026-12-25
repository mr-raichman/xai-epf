"""The numbers of a pass, in files of a single schema.

They are made from the files the pass saved, and go beside the figures.
"""

import pathlib
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from xai_epf.door import Door
from xai_epf.shared.tables.rows import Row

# The columns of every file, and those that are integers, which with an empty cell
# pandas would write as decimals, `3.0`.
_COLUMNS = (
    "measure",
    "family",
    "other_family",
    "seed",
    "rank",
    "hour",
    "subject",
    "other_subject",
    "value",
    "unit",
)
_INTEGERS = ("seed", "rank", "hour")

# The scores each fitted model's file carries.
_SCORES = ("r2", "mae")


class _Family(NamedTuple):
    """What the numbers and the figures read of the fitted models of a complete family.

    By `(seed, configuration)`: the R² and the MAE, `scores`; of an interpreted family,
    what `measures.summarised` returns, without the rows, `summaries`; and of the one
    that has a day counter, the counter's share, `counters`. By seed: what `_best`
    returns of its best configuration, `best`; what `_stability` returns of one with
    some contribution, `stabilities`; and of the first of these alone, the arrays of its
    first model with some, `first`, which the figures draw.
    """

    scores: dict[tuple[int, int], dict[str, float]]
    summaries: dict[tuple[int, int], dict[str, Any] | None]
    counters: dict[tuple[int, int], float]
    best: dict[int, dict[str, Any]]
    stabilities: dict[int, dict[str, tuple[float, float]]]
    first: dict[int, dict[str, np.ndarray]]


def _scored(model: dict[str, np.ndarray]) -> dict[str, float]:
    """Return the R² and the MAE of a fitted model, by its arrays."""
    return {name: model[name].item() for name in _SCORES}


def _of_family(
    door: Door, files: dict[tuple[int, int], pathlib.Path], record: dict[str, Any]
) -> _Family:
    """Return what is read of a complete family, each of its `files` read once.

    It reads one file and then the other, and the rows of a seed are not there while the
    next is read. `record` is the family's.
    """
    import itertools

    found = _Family({}, {}, {}, {}, {}, {})
    for seed, fits in itertools.groupby(files.items(), key=lambda fit: fit[0][0]):
        _take_seed(door, seed, list(fits), record, found)
    return found


def _take_seed(
    door: Door,
    seed: int,
    fits: list[tuple[tuple[int, int], pathlib.Path]],
    record: dict[str, Any],
    found: _Family,
) -> None:
    """Put in `found` what is read of the fitted models of a seed, by their `fits`.

    The rows of each model serve the seed's stability alone, and leave the summary.
    """
    for (_, rank), path in fits:
        _take_model(
            door,
            path,
            seed,
            rank,
            record,
            found.scores,
            found.summaries,
            found.counters,
            found.best,
            found.first,
        )
    summaries = [found.summaries.get(key) for key, _ in fits]
    kept = [summary for summary in summaries if summary]
    if kept:
        found.stabilities[seed] = _stability(kept)
    for summary in kept:
        del summary["rows"]


def _take_model(
    door: Door,
    path: pathlib.Path,
    seed: int,
    rank: int,
    record: dict[str, Any],
    scores: dict[tuple[int, int], dict[str, float]],
    summaries: dict[tuple[int, int], dict[str, Any] | None],
    counters: dict[tuple[int, int], float],
    best: dict[int, dict[str, Any]],
    first: dict[int, dict[str, np.ndarray]],
) -> None:
    """Read the fitted model of a seed and a rank, `path`, into a family's `_Family`.

    Into each of its fields that one model gives, as `_Family` says.
    """
    from xai_epf.shared.tables import measures

    model = door.read_arrays(path)
    scores[seed, rank] = _scored(model)
    if not rank:
        best[seed] = _best(path, model)
    if record.get("counter") is not None:
        counters[seed, rank] = measures.counter_share(model, record["counter"])
    if record.get("interpreted"):
        selection = record.get("selection", False)
        summary = measures.summarised(model, selection=selection)
        summaries[seed, rank] = summary
        if summary and not first:
            first[seed] = model


def _best(path: pathlib.Path, model: dict[str, np.ndarray]) -> dict[str, Any]:
    """Return what is read of the best configuration of a seed, by its arrays, `model`.

    Its test days, `days`, and the prediction and the price of each one, `predicted` and
    `actual`, `(days, 24)`; its training and validation days, `days_training` and
    `days_validation`; and what it carries of `training_mae` and `training_mse`. It
    fails if the rows of its file, `path`, are not those of the days it says.
    """
    from xai_epf.shared import paths
    from xai_epf.shared.calendar.hours_per_day import HOURS_PER_DAY

    days = model["days_test"]
    if model["predicted"].size != len(days) * HOURS_PER_DAY:
        raise ValueError(
            f"{paths.relative(path)}: {model['predicted'].size} rows for "
            f"{len(days)} test days"
        )
    return {
        "days": days,
        "days_training": model["days_training"],
        "days_validation": model["days_validation"],
        "predicted": model["predicted"].reshape(len(days), -1),
        "actual": model["actual"].reshape(len(days), -1),
    } | {
        name: model[name].item()
        for name in ("training_mae", "training_mse")
        if name in model
    }


def _ordered(rows: list[Row]) -> list[Row]:
    """Return the rows in the order of measure, family, seed, rank and hour.

    The measures, and what is measured in each, keep the order of the input, and an
    empty key goes before the full ones.
    """
    measures = list(dict.fromkeys(row["measure"] for row in rows))
    return sorted(rows, key=lambda row: (measures.index(row["measure"]), *_keys(row)))


def _keys(row: Row) -> list[str | float]:
    """Return the place of a row's family and its integer keys, -1 an empty one."""
    from xai_epf.shared import families

    family = row.get("family")
    keys = [row.get(name) for name in _INTEGERS]
    return [
        -1 if family is None else families.EVERY.index(family),
        *(-1 if key is None else key for key in keys),
    ]


def _written(door: Door, path: pathlib.Path, rows: list[Row]) -> pd.DataFrame:
    """Write the rows of a numbers file, whole or not at all, and return its table."""
    rows = _ordered(rows)
    frame = pd.DataFrame(rows, columns=_COLUMNS)
    for name in _INTEGERS:
        frame[name] = frame[name].astype("Int64")
    # A count, which with the decimals pandas would write as one of them, `3.0`.
    frame["value"] = pd.Series([row["value"] for row in rows], dtype=object)
    door.write(path, frame.to_csv(index=False, lineterminator="\n"))
    return frame


def _scores(
    door: Door, files: dict[tuple[int, int], pathlib.Path]
) -> dict[tuple[int, int], dict[str, float]]:
    """Return the R² and the MAE of each fitted model of a family, by its `files`."""
    return {
        key: _scored(door.read_arrays(path, _SCORES)) for key, path in files.items()
    }


def _main_written(
    door: Door,
    where: pathlib.Path,
    scores: dict[str, dict[tuple[int, int], dict[str, float]]],
    complete: list[str],
    records: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Write the main metrics of Part I of the pass `where`, and return their table."""
    from xai_epf.shared.shared.number_files import PART_I_MAIN
    from xai_epf.shared.tables import metrics
    from xai_epf.shared.tables.dividing import dividing

    denominator = next(iter(dividing(scores, records, "main")), None)
    return _written(
        door, where / PART_I_MAIN, metrics.part_i_main(scores, denominator, complete)
    )


def write_main(
    door: Door,
    where: pathlib.Path,
    records: dict[str, dict[str, Any]],
    files: dict[str, dict[tuple[int, int], pathlib.Path]],
    complete: list[str],
) -> None:
    """Write of the pass `where` only the main metrics of Part I, `part_i_main.csv`.

    `records`, `files` and `complete` are what `pass_files.read` returns of it.
    """
    scores = {family: _scores(door, held) for family, held in files.items()}
    _main_written(door, where, scores, complete, records)


def write(
    door: Door,
    where: pathlib.Path,
    records: dict[str, dict[str, Any]],
    files: dict[str, dict[tuple[int, int], pathlib.Path]],
    complete: list[str],
) -> tuple[
    dict[str, pd.DataFrame],
    dict[str, dict[int, dict[str, Any]]],
    dict[str, dict[int, dict[str, np.ndarray]]],
]:
    """Write the numbers of the pass `where` to its files, and return them.

    `records`, `files` and `complete` are what `pass_files.read` returns of it.

    Each file has a row per number, with the columns of `_COLUMNS`: the measure; the
    family and, of a measure between two, the other; the seed and the configuration of
    the model, by its rank in the seed's search; the hour, from 0 to 23, the code's;
    what is measured and, of a measure between two, the other; the value, with full
    precision, and its unit. A key that does not apply stays empty: `seed`, in a number
    over all the seeds; `rank` is 0 in one of the best configuration of a seed or in its
    mean over the seeds, and stays empty in one of all the configurations of a seed
    together; and `family`, in one of no family. A value that cannot exist, like the
    deviation of a single seed, stays empty in a row that is written all the same.
    pandas reads the exact values with `float_precision="round_trip"`, and not with its
    default reader, which moves their last digits.

    `part_i_main.csv`, the main metrics of Part I: `r2`, `mae` and `rmae` of each fitted
    model there is, `rmae` over the family whose record's `denominator` says `"main"`,
    `other_family`; and, of each complete family, `r2_mean`, `r2_std`, `mae_mean`,
    `mae_std`, `rmae_mean` and `rmae_std`, over the best configuration of each seed,
    `seed` empty.

    `part_i_secondary.csv`, the secondary ones, of the best configuration of each seed
    of each complete family: `rmse`, `mse`, `mdae`, `mean_error`, `wape`, `corr`,
    `wmae`, `cov_e`, `corr_f`, `mhd` and `mpd`; `rmae` over each copy that gives a
    secondary one; `deviation_from_best`, and `deviation_from_best_mean`, `seed` empty;
    `mae` and `r2` of each hour; over the main copy, `mase` and `rmsse`, and `rmae` of
    each hour, `rmae_year` of each year and `rmae_decile` of each price decile, from 1
    to 10, in `subject`, also over the seeds, `seed` empty; `price_decile_top`, the
    upper limit of each decile, `family` empty; of each family with the Ljung-Box test,
    `ljung_box_q`, `ljung_box_p` and `ljung_box_days` of the series stitched from all
    the seeds, `seed` empty, and of each seed, and `autocorrelation` of the stitched one
    at each lag, in `subject`; at each seed and ordered pair, `dm_day` and `dm_hour`,
    the p-value that `other_family` is more accurate than `family`; at each seed and
    pair in the families' order, `error_correlation`; and, over the seeds, `seed` empty,
    of each pair in that order, `t_test`, `t_statistic`, `t_left`, `t_rope` and
    `t_right`, over the MAE of `family` minus that of `other_family`, `t_left` for
    `family` more accurate.

    `part_ii_main.csv`, the main measures of Part II, of each complete interpreted
    family, each seed the mean of its models with some contribution, `rank` empty:
    `share` of each group and `slope` per GW of each series with a dependence panel, in
    `subject`, and their `share_mean`, `share_std`, `slope_mean` and `slope_std`, `seed`
    empty; `sign` of each `slope_mean` and `sign_against`, the seeds that do not show
    it; `order_against` of each pair of groups, `subject` the one the mean puts above
    `other_subject`; of the family with interactions, `partner_strength` of each series,
    `subject`, with each group, `other_subject`, at the best configuration of each seed,
    and `partner_strength_mean` and `partner_seeds`, the seeds where the group is among
    the three strongest, `seed` empty; of the family whose record says `selection`,
    `selection` of each column, in `subject`, at each hour and, `hour` empty, at all;
    and `models_without_contribution` of each seed.

    `part_ii_secondary.csv`, the secondary ones, of the models with some contribution:
    `model_share` and `model_slope` of each fitted model; of each family,
    `spearman_mean`, the mean of the Spearman correlation of the shares of each pair of
    models; `group_order`, each order of the groups by their share, in `subject`, and
    how many models have it; `stability_index` and `consensus_importance` of each group;
    `flip_rate` of each pair of groups; `between_seeds_share` and `between_seeds_slope`;
    at each seed and pair of families, `rank_correlation`, `pairwise_rank_agreement`,
    `feature_agreement`, `rank_agreement` and `sign_agreement`; with the day before's
    price, `own_hour` and `late_evening` at each predicted hour, of each seed and,
    `seed` empty, over all; and `counter_share` of each model of the family that has a
    day counter.

    It returns the table of each file by its name; and what the figures read of the same
    files, each read once: of each complete family, what `_best` returns of each seed,
    and of each interpreted one, the arrays of its first model with some contribution,
    by its seed.
    """
    from xai_epf.shared.shared.number_files import (
        PART_I_MAIN,
        PART_I_SECONDARY,
        PART_II_MAIN,
        PART_II_SECONDARY,
    )
    from xai_epf.shared.tables import metrics, part_ii_main, part_ii_secondary

    read = {
        family: _of_family(door, files[family], records[family]) for family in complete
    }
    scores = {
        family: read[family].scores if family in read else _scores(door, held)
        for family, held in files.items()
    }
    numbers = {PART_I_MAIN: _main_written(door, where, scores, complete, records)}
    best = {family: found.best for family, found in read.items()}
    numbers[PART_I_SECONDARY] = _written(
        door,
        where / PART_I_SECONDARY,
        metrics.part_i_secondary(best, records) + metrics.part_i_tests(best),
    )
    interpreted = {
        family: found
        for family, found in read.items()
        if records[family].get("interpreted")
    }
    summaries = {family: found.summaries for family, found in interpreted.items()}
    numbers[PART_II_MAIN] = _written(
        door, where / PART_II_MAIN, part_ii_main.part_ii_main(summaries, records)
    )
    stabilities = {family: found.stabilities for family, found in interpreted.items()}
    counters = {
        family: found.counters for family, found in read.items() if found.counters
    }
    numbers[PART_II_SECONDARY] = _written(
        door,
        where / PART_II_SECONDARY,
        part_ii_secondary.part_ii_secondary(summaries, stabilities, counters),
    )
    return numbers, best, {family: found.first for family, found in interpreted.items()}


def _stability(models: list[dict[str, Any]]) -> dict[str, tuple[float, float]]:
    """Return, of each group, the deviation among a seed's models and its magnitude.

    `models` are those of a seed with some contribution, as `summarised` returns them,
    which explain the same rows. The deviation is the mean over the rows of the sample
    standard deviation among the models of the group's contribution to the row, NaN with
    a single model, that of the stability index of Caraker et al. (2026b); the
    magnitude, the mean absolute contribution of all.
    """
    stacked = np.stack([one["rows"] for one in models])
    names = list(models[0]["magnitudes"])
    deviation = (
        stacked.std(axis=0, ddof=1).mean(axis=0)
        if len(models) > 1
        else np.full(len(names), np.nan)
    )
    magnitude = np.abs(stacked).mean(axis=(0, 1))
    return {
        name: (float(one), float(other))
        for name, one, other in zip(names, deviation, magnitude, strict=True)
    }
