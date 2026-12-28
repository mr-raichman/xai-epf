"""The contribution of each group to each row, coloured by the group's value."""

from typing import TYPE_CHECKING

import numpy as np

from xai_epf.look import style
from xai_epf.passes.measures.gathered import First

if TYPE_CHECKING:
    from xai_epf.outside.matplotlib import Drawing, Panel

# The height of a panel over its width.
_ASPECT = 0.3

# How far the points stand from a group's row, in rows.
_JITTER = 0.3

# The diameter of a point, in points, by eye, between those of 0.55 and 2 that were
# tried for it.
_DOT = 1.4

# The quantiles of a group's value between which the colour scale goes.
_RANGE = (0.05, 0.95)


def drawing(first: dict[str, First], group_labels: dict[str, str]) -> "Drawing":
    """Return a panel per family, of its first model with some contribution."""
    from xai_epf.look import figure
    from xai_epf.passes.explanation import by_group, group_values
    from xai_epf.passes.figures import labels
    from xai_epf.seeds import seeded
    from xai_epf.units import UNITLESS

    drawing = figure.panel_grid(len(first), 1, _ASPECT, shared_x=False, shared_y=False)
    rng = np.random.default_rng(seeded("beeswarm"))
    for panel, (family, model) in zip(drawing.panels, first.items(), strict=True):
        explanation = model.explanation
        names, contributions = by_group(model.contributions, explanation.groups)
        painted = group_values(
            explanation.inputs,
            explanation.columns,
            explanation.groups,
            len(contributions),
        )
        _swarm(panel, names, contributions, painted, rng, group_labels)
        panel.vertical(0, **style.GUIDE_LINE)
        panel.title(labels.with_unit(family, explanation.unit))
    figure.label_once(drawing, xlabel=("contribució del grup", UNITLESS), ylabel=None)
    return drawing


def _swarm(
    panel: "Panel",
    names: list[str],
    contributions: np.ndarray,
    painted: dict[str, np.ndarray],
    rng: np.random.Generator,
    group_labels: dict[str, str],
) -> None:
    """Draw a point per row and group, painted by the group's value at the row's hour.

    `contributions`, `(rows, groups)`, are those of `names`, and `painted` the value of
    each. The group that weighs most is at the top, as in the summary by groups of
    Pesenti and O'Sullivan (2026).
    """
    order = np.argsort(np.abs(contributions).mean(axis=0), kind="stable")
    for place, number in enumerate(order):
        value = painted[names[number]]
        low, high = np.nanquantile(value, _RANGE)
        panel.points(
            contributions[:, number],
            place + rng.uniform(-_JITTER, _JITTER, len(value)),
            by_value=np.clip((value - low) / ((high - low) or 1), 0, 1),
            scale=style.VALUE_SCALE,
            size=_DOT,
            bordered=False,
            on_top=False,
            as_image=True,
        )
    panel.yticks(
        np.arange(len(order)), [group_labels[names[number]] for number in order]
    )
