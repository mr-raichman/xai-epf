"""The figures of the interactions a fitted model saved, one per series."""

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from xai_epf.door import Door
from xai_epf.shared.colour import Colour
from xai_epf.shared.look import figure, figure_labels

if TYPE_CHECKING:
    from xai_epf.outside.matplotlib import Drawing, Panel

# Panels of the interactions per row, and the height of each one over its width.
_INTERACTIONS_PER_ROW = 2
_INTERACTIONS_ASPECT = 3 / 4


def interaction_figures(
    door: Door,
    folder: Path,
    seed: int,
    model: Mapping[str, np.ndarray],
    main: pd.DataFrame,
    colour: Colour,
) -> None:
    """Draw the interactions of each series with a panel of a fitted model, `model`.

    It is that of the seed `seed` of the family in `folder`, at its rows of
    interactions. Per series, a figure, `interactions_<series>.svg`: the whole
    dependence and the effect without interactions, of `colour`, the family's colour,
    and the interaction with each of the `PARTNERS` strongest groups with it in the
    model, from the numbers of Part II, `main`, with the colour of the group's value at
    the row's hour.
    """
    from xai_epf.shared.figures import group_values
    from xai_epf.shared.shared.saved_explanations import (
        contribution_unit,
        contributions,
        group_members,
        interactions,
    )

    rows = model["interaction_rows"]
    values = contributions.contributions(model)
    coloured = {
        name: value[rows]
        for name, value in group_values.group_values(model, len(values)).items()
    }
    unit = contribution_unit.unit(model)
    for name, by_group in interactions.interactions(model).items():
        whole = values[rows, group_members.members(model, name).item()]
        partners = _partners(main, folder.name, seed, name)
        drawing = _of_series(name, whole, by_group, partners, coloured, colour, unit)
        figure.save(door, drawing, folder, f"interactions_{name}")


def _partners(main: pd.DataFrame, family: str, seed: int, name: str) -> list[str]:
    """Return the `PARTNERS` strongest groups with a series, from the strongest.

    They are those of the best configuration of a family at a seed, from `main`, the
    numbers of Part II.
    """
    from xai_epf.shared.figures import measure_rows
    from xai_epf.shared.shared.interaction_partners import PARTNERS

    strengths = measure_rows.rows(
        main, "partner_strength", family, seed=seed, rank=0, subject=name
    )
    strongest = strengths.sort_values("value", ascending=False, kind="stable")
    return list(strongest["other_subject"])[:PARTNERS]


def _of_series(
    name: str,
    whole: np.ndarray,
    by_group: dict[str, np.ndarray],
    partners: list[str],
    coloured: dict[str, np.ndarray],
    colour: Colour,
    unit: str,
) -> "Drawing":
    """Return the figure of the interactions of a series, whose contribution is `whole`.

    `by_group` gives its effect without interactions, under its own name, and its
    interaction with each other group; `partners`, the groups that are drawn;
    `coloured`, the value of each group; and `unit`, that of the contributions.
    """
    from xai_epf.shared.shared.per_gw import PER_GW

    x = coloured[name] / PER_GW
    drawing = figure.panel_grid(
        2 + len(partners),
        _INTERACTIONS_PER_ROW,
        _INTERACTIONS_ASPECT,
        shared_x=True,
        shared_y=False,
    )
    first, second, *others = drawing.panels
    _effect(first, x, whole, "sencera", colour)
    _effect(second, x, by_group[name], "sense interaccions", colour)
    for panel, partner in zip(others, partners, strict=False):
        _interaction(drawing, panel, x, by_group[partner], partner, coloured[partner])
    label, _ = figure_labels.group(name)
    figure.label_once(drawing, (label, "GW"), ("contribució", unit))
    return drawing


def _effect(
    panel: "Panel", x: np.ndarray, y: np.ndarray, title: str, colour: Colour
) -> None:
    """Draw the effect `y` of a series against its value, `x`, of one `colour`."""
    figure.draw_points(panel, x, y, colour)
    panel.title(title)


def _interaction(
    drawing: "Drawing",
    panel: "Panel",
    x: np.ndarray,
    y: np.ndarray,
    partner: str,
    values: np.ndarray,
) -> None:
    """Draw the interaction `y` of a series with a group, `partner`, against its value.

    Each point is painted by the group's value, `values`, which a colour bar explains.
    """
    from xai_epf.shared.look.unit_label import unit_label

    label, unit = figure_labels.group(partner)
    figure.draw_painted_points(panel, x, y, values)
    figure.colorbar(drawing, panel, panel, unit_label("valor del grup", unit))
    panel.title(f"amb {label}")
