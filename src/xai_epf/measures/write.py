"""The four files of measures of a pass, made and written."""

from collections.abc import Collection
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from xai_epf.measures import table
from xai_epf.measures.gathered import First
from xai_epf.passes.family_record import FamilyRecord
from xai_epf.passes.fitted_model import Forecast
from xai_epf.passes.held import Held
from xai_epf.system import System


class Results(NamedTuple):
    forecasts_main: pd.DataFrame
    forecasts_secondary: pd.DataFrame
    explanations_main: pd.DataFrame
    explanations_secondary: pd.DataFrame
    # Of the best configuration of each seed.
    forecasts: dict[str, dict[int, Forecast]]
    first: dict[str, First | None]
    # The Spearman correlation of each pair of models with some contribution.
    pairs: dict[str, np.ndarray]


def write(
    system: System, where: Path, held: Held, at_the_hour: Collection[str]
) -> Results:
    """`at_the_hour` are the groups of columns read at the hour of the row."""
    from xai_epf.measures.explanations import main as explained_main
    from xai_epf.measures.explanations import secondary as explained_secondary
    from xai_epf.measures.forecasts import comparisons, secondary
    from xai_epf.measures.gathered import gathered

    records = {family: held.records[family] for family in held.complete}
    read = {
        family: gathered(system, held.files[family], record, at_the_hour)
        for family, record in records.items()
    }
    forecasts_main = _main(
        system,
        where,
        held.records,
        held.complete,
        {
            family: read[family].scores if family in read else _scores(system, files)
            for family, files in held.files.items()
        },
    )
    forecasts = {family: found.forecasts for family, found in read.items()}
    forecasts_secondary = table.write(
        system,
        where / table.FORECASTS_SECONDARY,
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
    explanations_main = table.write(
        system, where / table.EXPLANATIONS_MAIN, explained_main.rows(summaries)
    )
    pairs = {
        family: explained_secondary.spearman_pairs(
            [one for one in found.values() if one]
        )
        for family, found in summaries.items()
    }
    explanations_secondary = table.write(
        system,
        where / table.EXPLANATIONS_SECONDARY,
        explained_secondary.rows(
            summaries,
            {family: found.stabilities for family, found in interpreted.items()},
            {family: found.counters for family, found in read.items()},
            pairs,
        ),
    )
    return Results(
        forecasts_main,
        forecasts_secondary,
        explanations_main,
        explanations_secondary,
        forecasts,
        {family: found.first for family, found in interpreted.items()},
        pairs,
    )


def write_main(system: System, where: Path, held: Held) -> None:
    scores = {family: _scores(system, files) for family, files in held.files.items()}
    _main(system, where, held.records, held.complete, scores)


def _scores(
    system: System, files: dict[tuple[int, int], Path]
) -> dict[tuple[int, int], dict[str, float]]:
    from xai_epf.passes import fitted_model

    return {key: fitted_model.scores(system, path) for key, path in files.items()}


def _main(
    system: System,
    where: Path,
    records: dict[str, FamilyRecord],
    complete: list[str],
    scores: dict[str, dict[tuple[int, int], dict[str, float]]],
) -> pd.DataFrame:
    from xai_epf.measures.forecasts import main

    # A family whose record was deleted has scores all the same.
    denominator = _main_copy(
        {family: records[family] for family in scores if family in records}
    )
    return table.write(
        system, where / table.FORECASTS_MAIN, main.rows(scores, denominator, complete)
    )


def _main_copy(records: dict[str, FamilyRecord]) -> str | None:
    return next(iter(_dividing(records, "main")), None)


def _dividing(records: dict[str, FamilyRecord], which: str) -> list[str]:
    return [family for family, record in records.items() if record.denominator == which]
