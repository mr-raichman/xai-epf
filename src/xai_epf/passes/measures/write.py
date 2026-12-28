"""The four files of measures of a pass, made and written."""

from collections.abc import Collection
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from xai_epf.door import Door
from xai_epf.passes.family_record import FamilyRecord
from xai_epf.passes.fitted_model import Forecast
from xai_epf.passes.held import Held
from xai_epf.passes.measures import table
from xai_epf.passes.measures.gathered import First


class Results(NamedTuple):
    """The table of each file, and what else the figures draw, read with it.

    By family: of each complete one, the forecast of the best configuration of each
    seed, `forecasts`; and of each interpreted one, its first model with some
    contribution, `first`, and the Spearman correlation of each pair of those, `pairs`.
    """

    part_i_main: pd.DataFrame
    part_i_secondary: pd.DataFrame
    part_ii_main: pd.DataFrame
    part_ii_secondary: pd.DataFrame
    forecasts: dict[str, dict[int, Forecast]]
    first: dict[str, First | None]
    pairs: dict[str, np.ndarray]


def write(door: Door, where: Path, held: Held, at_the_hour: Collection[str]) -> Results:
    """Write the four files, each fitted model read once.

    `at_the_hour` are the groups of columns read at the hour of the row.
    """
    from xai_epf.passes.measures.gathered import gathered
    from xai_epf.passes.measures.part_i import comparisons, secondary
    from xai_epf.passes.measures.part_ii import main as main_ii
    from xai_epf.passes.measures.part_ii import secondary as secondary_ii

    records = {family: held.records[family] for family in held.complete}
    read = {
        family: gathered(door, held.files[family], record, at_the_hour)
        for family, record in records.items()
    }
    part_i_main = _main(
        door,
        where,
        held.records,
        held.complete,
        {
            family: read[family].scores if family in read else _scores(door, files)
            for family, files in held.files.items()
        },
    )
    forecasts = {family: found.forecasts for family, found in read.items()}
    part_i_secondary = table.write(
        door,
        where / table.PART_I_SECONDARY,
        secondary.rows(
            forecasts,
            _main_copy(records),
            _dividing(records, "secondary"),
            [family for family, record in records.items() if record.ljung_box_tested],
            [
                family
                for family, record in records.items()
                if record.interpreted or record.benchmark
            ],
        )
        + comparisons.rows(forecasts),
    )
    interpreted = {
        family: found for family, found in read.items() if records[family].interpreted
    }
    summaries = {family: found.summaries for family, found in interpreted.items()}
    part_ii_main = table.write(
        door, where / table.PART_II_MAIN, main_ii.rows(summaries)
    )
    pairs = {
        family: secondary_ii.spearman_pairs([one for one in found.values() if one])
        for family, found in summaries.items()
    }
    part_ii_secondary = table.write(
        door,
        where / table.PART_II_SECONDARY,
        secondary_ii.rows(
            summaries,
            {family: found.stabilities for family, found in interpreted.items()},
            {family: found.counters for family, found in read.items()},
            pairs,
        ),
    )
    return Results(
        part_i_main,
        part_i_secondary,
        part_ii_main,
        part_ii_secondary,
        forecasts,
        {family: found.first for family, found in interpreted.items()},
        pairs,
    )


def write_main(door: Door, where: Path, held: Held) -> None:
    """Write the main metrics of Part I alone, `part_i_main.csv`."""
    scores = {family: _scores(door, files) for family, files in held.files.items()}
    _main(door, where, held.records, held.complete, scores)


def _scores(
    door: Door, files: dict[tuple[int, int], Path]
) -> dict[tuple[int, int], dict[str, float]]:
    from xai_epf.passes import fitted_model

    return {key: fitted_model.scores(door, path) for key, path in files.items()}


def _main(
    door: Door,
    where: Path,
    records: dict[str, FamilyRecord],
    complete: list[str],
    scores: dict[str, dict[tuple[int, int], dict[str, float]]],
) -> pd.DataFrame:
    from xai_epf.passes.measures.part_i import main

    denominator = _main_copy({family: records[family] for family in scores})
    return table.write(
        door, where / table.PART_I_MAIN, main.rows(scores, denominator, complete)
    )


def _main_copy(records: dict[str, FamilyRecord]) -> str | None:
    """Return the family that divides the main rMAE, None where no record says so."""
    return next(iter(_dividing(records, "main")), None)


def _dividing(records: dict[str, FamilyRecord], which: str) -> list[str]:
    """Return the families that divide an rMAE, `which` the main or the secondary."""
    return [family for family, record in records.items() if record.denominator == which]
