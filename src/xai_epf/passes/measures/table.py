"""A file of measures: a row a value, in one schema, and how one is found there.

Each row says the measure; the family and, of a measure between two, the other; the seed
and the configuration of the model, by its rank in the seed's search; the hour, from 0
to 23, the code's; what is measured, `subject`, and, of a measure between two, the
other; the value, with full precision, and its unit. A key that does not apply stays
empty: `seed`, in a value over all the seeds; `rank` is 0 in one of the best
configuration of a seed or in its mean over the seeds, and stays empty in one of all the
configurations of a seed together; and `family`, in one of no family. A value that
cannot exist, like the deviation of a single seed, stays empty in a row that is written
all the same. pandas reads the exact values with `float_precision="round_trip"`, and not
with its default reader, which moves their last digits.

`part_i_main.csv`, the main metrics of Part I: `r2`, `mae` and `rmae` of each fitted
model there is, `rmae` over the main copy, `other_family`; and, of each complete family,
`r2_mean`, `r2_std`, `mae_mean`, `mae_std`, `rmae_mean` and `rmae_std`, over the best
configuration of each seed, `seed` empty.

`part_i_secondary.csv`, the secondary ones, of the best configuration of each seed of
each complete family: `rmse`, `mse`, `mdae`, `mean_error`, `wape`, `corr`, `wmae`,
`cov_e`, `corr_f`, `mhd` and `mpd`; `rmae` over each copy that gives a secondary one;
`deviation_from_best`, and `deviation_from_best_mean`, `seed` empty; `mae` and `r2` of
each hour; over the main copy, `mase` and `rmsse`, and `rmae` of each hour, `rmae_year`
of each year and `rmae_decile` of each price decile, from 1 to 10, in `subject`, also
over the seeds, `seed` empty; `price_decile_top`, the upper limit of each decile,
`family` empty; of each family with the Ljung-Box test, `ljung_box_q`, `ljung_box_p` and
`ljung_box_days` of the series stitched from all the seeds, `seed` empty, and of each
seed, and `autocorrelation` of the stitched one at each lag, in `subject`; at each seed
and ordered pair, `dm_day` and `dm_hour`, the p-value that `other_family` is more
accurate than `family`; at each seed and pair in the families' order,
`error_correlation`; and, over the seeds, `seed` empty, of each pair in that order,
`t_test`, `t_statistic`, `t_left`, `t_rope` and `t_right`, over the MAE of `family`
minus that of `other_family`, `t_left` for `family` more accurate.

`part_ii_main.csv`, the main measures of Part II, of each complete interpreted family,
each seed the mean of its models with some contribution, `rank` empty: `share` of each
group and `slope` per GW of each series with a dependence panel, in `subject`, and their
`share_mean`, `share_std`, `slope_mean` and `slope_std`, `seed` empty; `sign` of each
`slope_mean` and `sign_against`, the seeds that do not show it; `order_against` of each
pair of groups, `subject` the one the mean puts above `other_subject`; of the family
with interactions, `partner_strength` of each series, `subject`, with each group,
`other_subject`, at the best configuration of each seed, and `partner_strength_mean` and
`partner_seeds`, the seeds where the group is among the strongest partners, `seed`
empty; of the family that selects its columns, `selection` of each one, in `subject`, at
each hour and, `hour` empty, at all; and `models_without_contribution` of each seed.

`part_ii_secondary.csv`, the secondary ones, of the models with some contribution:
`model_share` and `model_slope` of each fitted model; of each family, `spearman_mean`,
the mean of the Spearman correlation of the shares of each pair of models;
`group_order`, each order of the groups by their share, in `subject`, and how many
models have it; `stability_index` and `consensus_importance` of each group; `flip_rate`
of each pair of groups; `between_seeds_share` and `between_seeds_slope`; at each seed
and pair of families, `rank_correlation`, `pairwise_rank_agreement`,
`feature_agreement`, `rank_agreement` and `sign_agreement`; with the day before's price,
`own_hour` and `late_evening` at each predicted hour, of each seed and, `seed` empty,
over all; and `counter_share` of each model of the family that has a day counter.
"""

from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from xai_epf.door import Door

# A value with the keys that apply to it, of the columns of the files.
type Row = dict[str, str | float | None]

PART_I_MAIN = "part_i_main.csv"
PART_I_SECONDARY = "part_i_secondary.csv"
PART_II_MAIN = "part_ii_main.csv"
PART_II_SECONDARY = "part_ii_secondary.csv"

# The columns that are integers, which with an empty cell pandas would write as
# decimals, `3.0`.
_INTEGERS = ("seed", "rank", "hour")

_COLUMNS = (
    "measure",
    "family",
    "other_family",
    *_INTEGERS,
    "subject",
    "other_subject",
    "value",
    "unit",
)


def row(
    measure: str,
    family: str | None,
    value: float,
    unit: str,
    **keys: str | float | None,
) -> Row:
    return {"measure": measure, "family": family, **keys, "value": value, "unit": unit}


def write(door: Door, path: Path, rows: list[Row]) -> pd.DataFrame:
    """Write a file of measures and return its table.

    In the order of measure, family, seed, rank and hour, an empty key before the full
    ones. The measures, and what is measured in each, keep the order of `rows`.
    """
    measures = list(dict.fromkeys(row["measure"] for row in rows))
    rows = sorted(rows, key=lambda row: (measures.index(row["measure"]), *_place(row)))
    frame = pd.DataFrame(rows, columns=_COLUMNS)
    for name in _INTEGERS:
        frame[name] = frame[name].astype("Int64")
    # A count, which with the decimals pandas would write as one of them, `3.0`.
    frame["value"] = pd.Series([row["value"] for row in rows], dtype=object)
    door.write(path, frame.to_csv(index=False, lineterminator="\n"))
    return frame


def _place(row: Row) -> list[str | float]:
    from xai_epf.passes.models import families

    family = row.get("family")
    keys = [row.get(name) for name in _INTEGERS]
    return [
        -1 if family is None else families.EVERY.index(family),
        *(-1 if key is None else key for key in keys),
    ]


def rows(
    frame: pd.DataFrame, measure: str, family: str | None, **keys: str | int | None
) -> pd.DataFrame:
    """Return the rows of a measure and a family in the table of a file.

    A key with a value must have that value there, and one with None, be empty; `family`
    too. A key that is not given can be anything. The values of the rows, some of them
    counts there, come as decimal numbers.
    """
    found = frame[frame["measure"] == measure]
    for key, value in {"family": family, **keys}.items():
        found = found[found[key].isna() if value is None else found[key] == value]
    return found.astype({"value": float})


def number(
    frame: pd.DataFrame, measure: str, family: str | None, **keys: str | int | None
) -> float:
    """Return the value of the only row there is, and fail where it is not one."""
    return rows(frame, measure, family, **keys)["value"].item()


def having(
    frame: pd.DataFrame, measure: str, named: Iterable[str], **keys: str | int | None
) -> list[str]:
    """Return the families of `named` with some row of a measure."""
    return [
        family for family in named if not rows(frame, measure, family, **keys).empty
    ]
