"""The interactions of each series with its strongest partners."""

from collections.abc import Collection, Iterator
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from xai_epf.figures.look import figure
from xai_epf.figures.look.style import Colour
from xai_epf.measures.gathered import First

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
    """Each of `groups` is its label and its unit."""
    from xai_epf.measures.explanations.contributions import by_pair, group_values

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
    from xai_epf.measures.parameters import PARTNERS
    from xai_epf.measures.table import rows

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
    """`by_group` has, under `name` itself, its effect without interactions."""
    from xai_epf.measures.explanations.contributions import PER_GW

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
    label, unit = group
    figure.draw_painted_points(panel, x, y, values)
    figure.colorbar(drawing, panel, panel, figure.unit_label("valor del grup", unit))
    panel.title(f"amb {label}")
