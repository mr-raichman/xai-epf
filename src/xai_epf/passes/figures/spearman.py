"""How alike the models of each family rank the groups, by Spearman's correlation."""

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from xai_epf.look.style import Colour

if TYPE_CHECKING:
    from xai_epf.outside.matplotlib import Drawing

# The height of the figure, in mm.
_HEIGHT = 70


def drawing(
    secondary: pd.DataFrame, pairs: dict[str, np.ndarray], colours: dict[str, Colour]
) -> "Drawing":
    """Return a violin per family of `pairs`, the correlation of each two of its models.

    Their mean is in a line. Correlations all equal make no violin, only the line.
    """
    from xai_epf.look import figure, style
    from xai_epf.passes.figures.labels import of_families
    from xai_epf.passes.measures import table

    drawing = figure.canvas(1, 1, _HEIGHT, shared_y=False)
    (panel,) = drawing.panels
    spread = {
        position: family
        for position, (family, found) in enumerate(pairs.items())
        if len(found) > 1 and np.ptp(found) > 0
    }
    if spread:
        panel.violins(
            [pairs[family] for family in spread.values()],
            list(spread),
            style.BAR_WIDTH,
            [colours[family] for family in spread.values()],
        )
    half = style.BAR_WIDTH / 2
    for position, family in enumerate(pairs):
        mean = table.number(secondary, "spearman_mean", family)
        panel.segment(mean, position - half, position + half, style.TEXT_COLOUR)
    panel.xticks(range(len(pairs)), of_families(pairs))
    panel.ylabel("correlació de Spearman d'un parell de models")
    return drawing
