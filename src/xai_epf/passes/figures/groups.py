"""The importance of each group of columns, one family per panel."""

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from xai_epf.look import style
from xai_epf.look.style import Colour
from xai_epf.passes.measures import table

if TYPE_CHECKING:
    from xai_epf.outside.matplotlib import Drawing, Panel


def drawing(
    main: pd.DataFrame,
    secondary: pd.DataFrame,
    interpreted: list[str],
    colours: dict[str, Colour],
    group_labels: dict[str, str],
) -> "Drawing":
    """Return the mean of the seeds in a bar, and each fitted model in a point."""
    from xai_epf.look import figure
    from xai_epf.passes.figures import labels
    from xai_epf.passes.figures.parameters import FAMILY_ASPECT
    from xai_epf.units import UNITLESS

    drawing = figure.panel_grid(
        len(interpreted), 1, FAMILY_ASPECT, shared_x=True, shared_y=True
    )
    for panel, family in zip(drawing.panels, interpreted, strict=True):
        means = table.rows(main, "share_mean", family, seed=None)
        names = list(means["subject"])
        positions = np.arange(len(names))
        panel.bars(
            positions, means["value"], colour=colours[family], width=style.BAR_WIDTH
        )
        _models(panel, secondary, family, names)
    labels.title(drawing.panels, interpreted)
    panel.xticks(positions, [group_labels[name] for name in names], turned=90)
    figure.label_once(drawing, xlabel=None, ylabel=("part de la importància", UNITLESS))
    return drawing


def _models(
    panel: "Panel", secondary: pd.DataFrame, family: str, names: list[str]
) -> None:
    models = table.rows(secondary, "model_share", family)
    for _, one in models.groupby(["seed", "rank"]):
        panel.dots(
            np.arange(len(names)),
            one.set_index("subject").loc[names, "value"],
            colour=style.TEXT_COLOUR,
            size=style.MARKER_SIZE,
            opacity=style.POINT_OPACITY,
        )
