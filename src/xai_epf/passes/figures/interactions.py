"""The interactions of each series with its strongest partners."""

from collections.abc import Collection, Iterator
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from xai_epf.look import figure
from xai_epf.look.style import Colour
from xai_epf.passes.measures.gathered import First

if TYPE_CHECKING:
    from xai_epf.outside.matplotlib import Drawing, Panel

_PER_ROW = 2
# The height of a panel over its width.
_ASPECT = 3 / 4


def drawings(
    family: str,
    first: First,
    main: pd.DataFrame,
    colour: Colour,
    groups: dict[str, tuple[str, str]],
    at_the_hour: Collection[str],
) -> "Iterator[tuple[str, Drawing]]":
    """Yield each series and its drawing, of the first model with some contribution.

    At the rows its interactions are of: a model without them has no drawing.
    `groups` are the label and the unit of each group, and `at_the_hour` those read at
    the row's hour.
    """
    from xai_epf.passes.explanation import by_pair, group_values

    explanation, contributions = first.explanation, first.contributions
    rows, interactions = explanation.interaction_rows, explanation.interactions
    if rows is None or interactions is None:
        return
    # The group of each column.
    held = explanation.groups
    told = group_values(
        explanation.inputs, explanation.columns, held, len(contributions)
    )
    values = {name: value[rows] for name, value in told.items()}
    for name, by_group in by_pair(interactions, held, at_the_hour).items():
        whole = contributions[rows, np.flatnonzero(held == name).item()]
        partners = _partners(main, family, first.seed, first.rank, name)
        yield (
            name,
            _drawing(
                name,
                whole,
                by_group,
                partners,
                values,
                colour,
                groups,
                explanation.unit,
            ),
        )


def _partners(
    main: pd.DataFrame, family: str, seed: int, rank: int, name: str
) -> list[str]:
    """Return the strongest groups with a series, from the strongest.

    Those of the model of the family of a seed and a rank.
    """
    from xai_epf.passes.measures.parameters import PARTNERS
    from xai_epf.passes.measures.table import rows

    strengths = rows(
        main, "partner_strength", family, seed=seed, rank=rank, subject=name
    )
    strongest = strengths.sort_values("value", ascending=False, kind="stable")
    return list(strongest["other_subject"])[:PARTNERS]


def _drawing(
    name: str,
    whole: np.ndarray,
    by_group: dict[str, np.ndarray],
    partners: list[str],
    values: dict[str, np.ndarray],
    colour: Colour,
    groups: dict[str, tuple[str, str]],
    unit: str,
) -> "Drawing":
    """Return the panels of a series: its contribution, `whole`, and its parts.

    `by_group` gives its effect without interactions, under its own name, and its
    interaction with each other group; `values`, the value of each group; and `unit` is
    that of the contributions.
    """
    from xai_epf.passes.explanation import PER_GW

    x = values[name] / PER_GW
    drawing = figure.panel_grid(
        2 + len(partners), _PER_ROW, _ASPECT, shared_x=True, shared_y=False
    )
    first, second, *others = drawing.panels
    figure.draw_points(first, x, whole, colour)
    first.title("sencera")
    figure.draw_points(second, x, by_group[name], colour)
    second.title("sense interaccions")
    for panel, partner in zip(others, partners, strict=False):
        _interaction(
            drawing, panel, x, by_group[partner], values[partner], groups[partner]
        )
    label, _ = groups[name]
    figure.label_once(drawing, (label, "GW"), ("contribució", unit))
    return drawing


def _interaction(
    drawing: "Drawing",
    panel: "Panel",
    x: np.ndarray,
    y: np.ndarray,
    values: np.ndarray,
    group: tuple[str, str],
) -> None:
    """Draw the interaction `y` of a series with a group, against the series' value.

    Each point is painted by the group's value, `values`, which a colour bar explains.
    """
    label, unit = group
    figure.draw_painted_points(panel, x, y, values)
    figure.colorbar(drawing, panel, panel, figure.unit_label("valor del grup", unit))
    panel.title(f"amb {label}")
