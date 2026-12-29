"""Every figure of a pass, each drawn and saved before the next.

A drawing holds all that is drawn in it, too much for those of a pass to be kept.
"""

from collections.abc import Collection, Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from xai_epf.figures.look import figure
from xai_epf.inputs.information_sets import Group
from xai_epf.measures import table
from xai_epf.measures.gathered import First
from xai_epf.measures.write import Results
from xai_epf.passes.family_record import FamilyRecord
from xai_epf.passes.fitted_model import Forecast
from xai_epf.system import System

if TYPE_CHECKING:
    import numpy as np

    from xai_epf.outside.matplotlib import Colour, Drawing

# The name of each figure a pass can have, of the whole and of a family.
_FIGURES = (
    "performance",
    "rmae_by_*",
    "actual_against_forecast",
    "autocorrelation",
    "groups",
    "beeswarm",
    "spearman",
    "late_against_own",
    "*/dependence",
    "*/interactions_*",
)


def draw(
    system: System,
    where: Path,
    records: dict[str, FamilyRecord],
    results: Results,
    groups: Mapping[str, Group],
    at_the_hour: Collection[str],
) -> None:
    """Leave no figure of what the pass had and no longer has.

    `at_the_hour` are the groups of columns read at the hour of the row, and `groups`,
    those that come from a series.
    """
    import itertools

    from xai_epf.figures import labels
    from xai_epf.figures.colours import family_colours
    from xai_epf.passes import folder

    colours = family_colours()
    labelled = labels.of_groups(groups)
    group_labels = {name: label for name, (label, _) in labelled.items()}
    # A family none of whose models has a contribution has nothing to explain.
    explained = {
        family: one for family, one in results.first.items() if one is not None
    }
    drawn: set[Path] = set()
    for family, first in explained.items():
        drawn |= _save(
            system,
            folder.of_family(where, family),
            _of_family(
                family,
                first,
                results.explanations_main,
                results.explanations_secondary,
                colours[family],
                labelled,
                group_labels,
                at_the_hour,
            ),
        )
    drawn |= _save(
        system,
        where,
        _of_forecasts(
            results.forecasts_main,
            results.forecasts_secondary,
            results.forecasts,
            records,
            colours,
        ),
    )
    if explained:
        drawn |= _save(
            system,
            where,
            _of_explanations(
                results.explanations_main,
                results.explanations_secondary,
                explained,
                {family: results.pairs[family] for family in explained},
                colours,
                group_labels,
            ),
        )
    saved = (figure.saved(system, where, pattern) for pattern in _FIGURES)
    for path in set(itertools.chain.from_iterable(saved)) - drawn:
        system.unlink(path)


def _save(
    system: System, folder: Path, drawings: "Iterator[tuple[str, Drawing]]"
) -> set[Path]:
    return {figure.save(system, drawing, folder, name) for name, drawing in drawings}


def _of_family(
    family: str,
    first: First,
    main: pd.DataFrame,
    secondary: pd.DataFrame,
    colour: "Colour",
    groups: dict[str, tuple[str, str]],
    group_labels: dict[str, str],
    at_the_hour: Collection[str],
) -> "Iterator[tuple[str, Drawing]]":
    from xai_epf.figures.explanations import dependence, interactions
    from xai_epf.measures.explanations.contributions import present

    names = present(first.explanation.groups, at_the_hour)
    if names:
        yield (
            "dependence",
            dependence.drawing(
                family, first, names, main, secondary, colour, group_labels
            ),
        )
    for name, drawing in interactions.drawings(
        family, first, main, colour, groups, at_the_hour
    ):
        yield f"interactions_{name}", drawing


def _of_forecasts(
    main: pd.DataFrame,
    secondary: pd.DataFrame,
    forecasts: dict[str, dict[int, Forecast]],
    records: dict[str, FamilyRecord],
    colours: "dict[str, Colour]",
) -> "Iterator[tuple[str, Drawing]]":
    from xai_epf.figures.forecasts import breakdowns, correlograms, density, performance

    complete = list(forecasts)
    yield "performance", performance.drawing(main, complete, colours)
    yield from breakdowns.drawings(secondary, complete, colours)
    yield "actual_against_forecast", density.drawing(forecasts)
    tested = table.having(secondary, "ljung_box_q", complete, seed=None)
    if tested:
        # The same of each family of a pass, that of its information set.
        gap = records[tested[0]].gap
        yield "autocorrelation", correlograms.drawing(secondary, tested, gap, colours)


def _of_explanations(
    main: pd.DataFrame,
    secondary: pd.DataFrame,
    explained: dict[str, First],
    pairs: "dict[str, np.ndarray]",
    colours: "dict[str, Colour]",
    group_labels: dict[str, str],
) -> "Iterator[tuple[str, Drawing]]":
    from xai_epf.figures.explanations import beeswarm, evening, groups, spearman

    interpreted = list(explained)
    yield (
        "groups",
        groups.drawing(main, secondary, interpreted, colours, group_labels),
    )
    yield "beeswarm", beeswarm.drawing(explained, group_labels)
    yield "spearman", spearman.drawing(secondary, pairs, colours)
    reading = table.having(secondary, "own_hour", interpreted, seed=None)
    if reading:
        yield "late_against_own", evening.drawing(secondary, reading)
