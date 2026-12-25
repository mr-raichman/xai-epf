"""The dependence figure, which every explained model draws the same.

Drawn from a fitted model the pass saved.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from xai_epf.door import Door
from xai_epf.shared.colour import Colour

if TYPE_CHECKING:
    from xai_epf.outside.matplotlib import Panel

# Panels per row of the dependence, and the height of each one over its width.
_DEPENDENCE_PER_ROW = 2
_DEPENDENCE_ASPECT = 3.5 / 4.5


def dependence(
    door: Door,
    folder: Path,
    seed: int,
    model: Mapping[str, np.ndarray],
    main: pd.DataFrame,
    secondary: pd.DataFrame,
    colour: Colour,
) -> None:
    """Draw the contribution of each series with a panel against its value.

    The points, of `colour`, the family's colour, and the fitted line are of the fitted
    model `model`, the first of the family with some contribution, of the seed `seed`,
    and the title gives its slope and the mean and the sample deviation of those of the
    seeds, from the numbers of Part II, `main` and `secondary`, which are what Trebbien
    et al. (2023) read. A panel per series, `_DEPENDENCE_PER_ROW` per row, in
    `dependence.svg`.
    """
    from xai_epf.shared.look.figure import AXIS_TEXT_SIZE, panel_grid, save
    from xai_epf.shared.look.unit_label import unit_label
    from xai_epf.shared.shared import dependence_groups
    from xai_epf.shared.shared.saved_explanations import (
        contribution_unit,
        contributions,
    )

    present = dependence_groups.present(model)
    if not present:
        return
    values = contributions.contributions(model)
    drawing = panel_grid(
        len(present),
        _DEPENDENCE_PER_ROW,
        _DEPENDENCE_ASPECT,
        shared_x=False,
        shared_y=False,
    )
    # The model the figure draws, among those of the family.
    drawn = {"seed": seed, "rank": int(model["rank"])}
    for panel, name in zip(drawing.panels, present, strict=False):
        _against_value(panel, model, values, name, colour)
        panel.title(_slopes(main, secondary, folder.name, name, **drawn))
    drawing.ylabel(
        unit_label("contribució", contribution_unit.unit(model)), AXIS_TEXT_SIZE
    )
    save(door, drawing, folder, "dependence")


def _against_value(
    panel: "Panel",
    model: Mapping[str, np.ndarray],
    values: np.ndarray,
    name: str,
    colour: Colour,
) -> None:
    """Draw the contribution of a series against its value in GW, and its line.

    `values` are the contributions of `model`, and `colour`, that of the points.
    """
    from xai_epf.shared.look.figure import REFERENCE_LINE, draw_points
    from xai_epf.shared.look.figure_labels import group
    from xai_epf.shared.look.unit_label import unit_label
    from xai_epf.shared.shared.per_gw import PER_GW
    from xai_epf.shared.shared.saved_explanations import (
        contribution_line,
        contribution_pairs,
    )

    x, y = contribution_pairs.pairs(model, values, name)
    slope, intercept = contribution_line.line(model, values, name)
    draw_points(panel, x / PER_GW, y, colour)
    span = np.array([x.min(), x.max()]) / PER_GW
    panel.line(span, slope * span + intercept, **REFERENCE_LINE)
    label, _ = group(name)
    panel.xlabel(unit_label(label, "GW"))


def _slopes(
    main: pd.DataFrame, secondary: pd.DataFrame, family: str, name: str, **drawn: int
) -> str:
    """Return the title of a series: the slope drawn, and those of the seeds.

    `drawn` are the seed and the rank of the model drawn. Of the seeds, the mean and the
    sample deviation.
    """
    from xai_epf.shared.figures.measure_rows import number
    from xai_epf.shared.look.figure import catalan

    slope = number(secondary, "model_slope", family, subject=name, **drawn)
    mean, spread = (
        number(main, f"slope_{kind}", family, seed=None, subject=name)
        for kind in ("mean", "std")
    )
    return (
        f"pendent {catalan(f'{slope:.2g}')}\n"
        f"mitjana {catalan(f'{mean:.2g}')} ± {catalan(f'{spread:.2g}')}"
    )
