"""The numbers of a pass, in files of a single schema.

They are made from the files the pass saved, and go beside the figures.
"""

import pathlib

import numpy as np
import pandas as pd

from epf.shared import families
from epf.shared.family_folders.fitted_files import fitted_files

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


def _scores(where):
    """Return the R² and the MAE of each fitted model of a pass.

    By family, in the families' order, and by `(seed, configuration)`, of those that
    have any.
    """
    found = {
        family: {
            key: _scored(path) for key, path in fitted_files(where / family).items()
        }
        for family in families.EVERY
    }
    return {family: fits for family, fits in found.items() if fits}


def _scored(path):
    """Return the R² and the MAE of a fitted model, by its file."""
    with np.load(path) as model:
        return {name: model[name].item() for name in ("r2", "mae")}


def _explained(where, complete, records):
    """Return what the measures of Part II read from the files of the families.

    Of each complete interpreted family, what `measures.summarised` returns of each
    fitted model, without the rows, and what `_stability` returns of each seed; and of
    the one that has a day counter, the counter's share of each model.
    """
    counters = {
        family: {
            key: _counted(path, records[family]["counter"])
            for key, path in fitted_files(where / family).items()
        }
        for family in complete
        if records[family].get("counter") is not None
    }
    models, stabilities = {}, {}
    for family in complete:
        if records[family].get("interpreted"):
            models[family], stabilities[family] = _summaries(
                where / family, records[family].get("selection", False)
            )
    return models, stabilities, counters


def _counted(path, counter):
    """Return the share of the day counter `counter` in a fitted model, by its file."""
    from epf.shared.tables.measures import counter_share

    with np.load(path) as model:
        return counter_share(model, counter)


def _summaries(folder, selection):
    """Return the summary of each fitted model of a family, and each seed's stability.

    It reads one file and then the other, and the rows of a seed are not there while
    the next is read.
    """
    import itertools

    models, stabilities = {}, {}
    files = fitted_files(folder)
    for seed, fits in itertools.groupby(files.items(), key=lambda fit: fit[0][0]):
        found, stability = _of_seed(fits, selection)
        models |= found
        if stability is not None:
            stabilities[seed] = stability
    return models, stabilities


def _of_seed(fits, selection):
    """Return the summary of each fitted model of a seed, and what `_stability` says.

    `fits` gives the file of each one. The rows of each model serve the stability alone,
    and stay out of the summary; without any model with some contribution, it is `None`.
    """
    found = {key: _summarised(path, selection) for key, path in fits}
    kept = [summary for summary in found.values() if summary]
    stability = _stability(kept) if kept else None
    for summary in kept:
        del summary["rows"]
    return found, stability


def _summarised(path, selection):
    """Return what `measures.summarised` returns of a fitted model, by its file."""
    from epf.shared.tables import measures

    with np.load(path) as model:
        return measures.summarised(model, selection=selection)


def _ordered(rows):
    """Return the rows in the order of measure, family, seed, rank and hour.

    The measures, and what is measured in each, keep the order of the input, and an
    empty key goes before the full ones.
    """
    measures = list(dict.fromkeys(row["measure"] for row in rows))
    return sorted(rows, key=lambda row: (measures.index(row["measure"]), *_keys(row)))


def _keys(row):
    """Return the place of a row's family and its integer keys, -1 an empty one."""
    family = row.get("family")
    return [
        -1 if family is None else families.EVERY.index(family),
        *(-1 if row.get(name) is None else row[name] for name in _INTEGERS),
    ]


def _written(path, rows):
    """Write the rows of a numbers file, whole or not at all, and return its table."""
    from epf.shared.whole_files import write_whole

    rows = _ordered(rows)
    frame = pd.DataFrame(rows, columns=_COLUMNS)
    for name in _INTEGERS:
        frame[name] = frame[name].astype("Int64")
    # A count, which with the decimals pandas would write as one of them, `3.0`.
    frame["value"] = pd.Series([row["value"] for row in rows], dtype=object)
    write_whole.write_whole(path, frame.to_csv(index=False, lineterminator="\n"))
    return frame


def _saved(
    where: pathlib.Path,
) -> tuple[dict[str, dict], list[str], dict[str, dict]]:
    """Return what the numbers of the pass `where` are made of.

    The scores of its families, as `_scores` returns them, those that are complete, and
    the record of each.
    """
    from epf.shared.family_folders import completion, family_record

    scores = _scores(where)
    complete = [family for family in scores if completion.complete(where / family)]
    records = {family: family_record.read(where / family) for family in scores}
    return scores, complete, records


def _main_written(
    where: pathlib.Path,
    scores: dict[str, dict],
    complete: list[str],
    records: dict[str, dict],
) -> pd.DataFrame:
    """Write the main metrics of Part I of the pass `where`, and return their table."""
    from epf.shared.shared.number_files import PART_I_MAIN
    from epf.shared.tables import metrics
    from epf.shared.tables.dividing import dividing

    denominator = next(iter(dividing(records, records, "main")), None)
    return _written(
        where / PART_I_MAIN, metrics.part_i_main(scores, denominator, complete)
    )


def write_main(where: pathlib.Path) -> None:
    """Write of the pass `where` only the main metrics of Part I, `part_i_main.csv`."""
    _main_written(where, *_saved(where))


def write(where: pathlib.Path) -> dict[str, pd.DataFrame]:
    """Write the numbers of the pass `where` to its files, and return them.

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

    It returns the table of each file by its name.
    """
    from epf.shared.family_folders.best_fits import best_fits
    from epf.shared.shared.number_files import (
        PART_I_MAIN,
        PART_I_SECONDARY,
        PART_II_MAIN,
        PART_II_SECONDARY,
    )
    from epf.shared.tables import metrics, part_ii_main, part_ii_secondary

    scores, complete, records = _saved(where)
    numbers = {PART_I_MAIN: _main_written(where, scores, complete, records)}
    best = best_fits(where, complete)
    numbers[PART_I_SECONDARY] = _written(
        where / PART_I_SECONDARY,
        metrics.part_i_secondary(best, records) + metrics.part_i_tests(best),
    )
    models, stabilities, counters = _explained(where, complete, records)
    numbers[PART_II_MAIN] = _written(
        where / PART_II_MAIN, part_ii_main.part_ii_main(models, records)
    )
    numbers[PART_II_SECONDARY] = _written(
        where / PART_II_SECONDARY,
        part_ii_secondary.part_ii_secondary(models, stabilities, counters),
    )
    return numbers


def _stability(models):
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
