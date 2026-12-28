"""The contribution of each series against its value, with its line."""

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
_ASPECT = 3.5 / 4.5


def drawing(
    family: str,
    first: First,
    names: list[str],
    main: pd.DataFrame,
    secondary: pd.DataFrame,
    colour: Colour,
    group_labels: dict[str, str],
) -> "Drawing":
    """Return a panel per group of `names`, those read at the hour of the row.

    The points and the line are of the first model with some contribution, and the title
    gives its slope beside those of the seeds, which are what Trebbien et al. (2023)
    read.
    """
    from xai_epf.look.style import AXIS_TEXT_SIZE
    from xai_epf.passes.explanation import pairs

    explanation, contributions = first.explanation, first.contributions
    drawing = figure.panel_grid(
        len(names), _PER_ROW, _ASPECT, shared_x=False, shared_y=False
    )
    for panel, name in zip(drawing.panels, names, strict=False):
        x, y = pairs(
            explanation.inputs,
            explanation.columns,
            explanation.groups,
            contributions,
            name,
        )
        _against_value(panel, x, y, colour)
        panel.xlabel(figure.unit_label(group_labels[name], "GW"))
        panel.title(_slopes(main, secondary, family, name, first.seed, first.rank))
    drawing.ylabel(figure.unit_label("contribució", explanation.unit), AXIS_TEXT_SIZE)
    return drawing


def _against_value(
    panel: "Panel", x: np.ndarray, y: np.ndarray, colour: Colour
) -> None:
    """Draw the contribution of a group against its value in GW, and its line."""
    from xai_epf.look.style import GUIDE_LINE
    from xai_epf.passes.explanation import PER_GW, line

    slope, intercept = line(x, y)
    figure.draw_points(panel, x / PER_GW, y, colour)
    span = np.array([x.min(), x.max()]) / PER_GW
    panel.line(span, slope * span + intercept, **GUIDE_LINE)


def _slopes(
    main: pd.DataFrame,
    secondary: pd.DataFrame,
    family: str,
    name: str,
    seed: int,
    rank: int,
) -> str:
    """Return a title: the slope of the model of a seed and a rank, and the seeds'.

    Of the seeds, the mean and the sample deviation.
    """
    from xai_epf.look.digits import catalan
    from xai_epf.passes.measures.table import number

    slope = number(secondary, "model_slope", family, subject=name, seed=seed, rank=rank)
    mean, spread = (
        number(main, f"slope_{kind}", family, seed=None, subject=name)
        for kind in ("mean", "std")
    )
    return (
        f"pendent {catalan(f'{slope:.2g}')}\n"
        f"mitjana {catalan(f'{mean:.2g}')} ± {catalan(f'{spread:.2g}')}"
    )
