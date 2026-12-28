"""Every figure of a pass, each drawn and saved before the next.

A drawing holds all that is drawn in it, too much for those of a pass to be kept.
"""

from collections.abc import Collection, Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from xai_epf.door import Door
from xai_epf.information_sets import Group
from xai_epf.look.style import Colour
from xai_epf.passes.family_record import FamilyRecord
from xai_epf.passes.fitted_model import Forecast
from xai_epf.passes.measures import table
from xai_epf.passes.measures.gathered import First
from xai_epf.passes.measures.write import Results

if TYPE_CHECKING:
    import numpy as np

    from xai_epf.outside.matplotlib import Drawing


def draw(
    door: Door,
    where: Path,
    records: dict[str, FamilyRecord],
    results: Results,
    groups: Mapping[str, Group],
    at_the_hour: Collection[str],
) -> None:
    """Draw the figures of the complete families of a pass, from its measures.

    `groups` are those of columns that come from a series, and `at_the_hour` the ones
    read at the hour of the row.
    """
    from xai_epf.passes import folder
    from xai_epf.passes.figures import labels
    from xai_epf.passes.figures.colours import family_colours

    colours = family_colours()
    labelled = labels.of_groups(groups)
    group_labels = {name: label for name, (label, _) in labelled.items()}
    # A family none of whose models has a contribution has nothing to explain.
    explained = {
        family: one for family, one in results.first.items() if one is not None
    }
    for family, first in explained.items():
        _save(
            door,
            folder.of_family(where, family),
            _of_family(
                family,
                first,
                results.part_ii_main,
                results.part_ii_secondary,
                colours[family],
                labelled,
                group_labels,
                at_the_hour,
            ),
        )
    _save(
        door,
        where,
        _part_i(
            results.part_i_main,
            results.part_i_secondary,
            results.forecasts,
            records,
            colours,
        ),
    )
    if explained:
        _save(
            door,
            where,
            _part_ii(
                results.part_ii_main,
                results.part_ii_secondary,
                explained,
                {family: results.pairs[family] for family in explained},
                colours,
                group_labels,
            ),
        )


def _save(door: Door, folder: Path, drawings: "Iterator[tuple[str, Drawing]]") -> None:
    from xai_epf.look import figure

    for name, drawing in drawings:
        figure.save(door, drawing, folder, name)


def _of_family(
    family: str,
    first: First,
    main: pd.DataFrame,
    secondary: pd.DataFrame,
    colour: Colour,
    groups: dict[str, tuple[str, str]],
    group_labels: dict[str, str],
    at_the_hour: Collection[str],
) -> "Iterator[tuple[str, Drawing]]":
    from xai_epf.passes.explanation import present
    from xai_epf.passes.figures import dependence, interactions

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


def _part_i(
    main: pd.DataFrame,
    secondary: pd.DataFrame,
    forecasts: dict[str, dict[int, Forecast]],
    records: dict[str, FamilyRecord],
    colours: dict[str, Colour],
) -> "Iterator[tuple[str, Drawing]]":
    from xai_epf.passes.figures import breakdowns, correlograms, density, performance

    complete = list(forecasts)
    yield "performance", performance.drawing(main, complete, colours)
    yield from breakdowns.drawings(secondary, complete, colours)
    yield "actual_against_forecast", density.drawing(forecasts)
    tested = table.having(secondary, "ljung_box_q", complete, seed=None)
    if tested:
        # The same of each family of a pass, that of its information set.
        gap = records[tested[0]].gap
        yield "autocorrelation", correlograms.drawing(secondary, tested, gap, colours)


def _part_ii(
    main: pd.DataFrame,
    secondary: pd.DataFrame,
    explained: dict[str, First],
    pairs: "dict[str, np.ndarray]",
    colours: dict[str, Colour],
    group_labels: dict[str, str],
) -> "Iterator[tuple[str, Drawing]]":
    from xai_epf.passes.figures import beeswarm, evening, groups, spearman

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
