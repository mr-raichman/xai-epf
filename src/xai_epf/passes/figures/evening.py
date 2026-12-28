"""What the previous day's price contributes at the hour predicted, and its evening."""

from typing import TYPE_CHECKING, NamedTuple

import pandas as pd

from xai_epf.passes.measures.parameters import LATE_HOURS

if TYPE_CHECKING:
    from xai_epf.outside.matplotlib import Drawing, Panel


class _Hours(NamedTuple):
    """Some hours of the day before, by the measure of what they contribute."""

    measure: str
    label: str
    # Of the model's colour, or of a legend's grey.
    shade: int


_HOURS = (
    _Hours("own_hour", "la mateixa hora del dia abans", 0),
    # Counted from 1, as OMIE numbers them.
    _Hours(
        "late_evening",
        f"les hores {LATE_HOURS[0] + 1} a {LATE_HOURS[-1] + 1} del dia abans, "
        "la mitjana",
        2,
    ),
)


def drawing(secondary: pd.DataFrame, reading: list[str]) -> "Drawing":
    """Return a panel per family of `reading`, those that read the day before's price.

    The legend is in greys, because it crosses families.
    """
    from xai_epf.look import figure
    from xai_epf.passes.figures.colours import grey
    from xai_epf.passes.figures.parameters import FAMILY_ASPECT
    from xai_epf.units import UNITLESS

    drawing = figure.panel_grid(
        len(reading), 1, FAMILY_ASPECT, shared_x=True, shared_y=False
    )
    for panel, family in zip(drawing.panels, reading, strict=True):
        _of_family(panel, secondary, family)
    figure.label_once(
        drawing, ("hora prevista", UNITLESS), ("contribució absoluta mitjana", UNITLESS)
    )
    drawing.legend([(grey(hours.shade), hours.label) for hours in _HOURS], len(_HOURS))
    return drawing


def _of_family(panel: "Panel", secondary: pd.DataFrame, family: str) -> None:
    """Draw the mean of the seeds at each predicted hour."""
    from xai_epf.days import HOURS_PER_DAY
    from xai_epf.passes.figures import labels
    from xai_epf.passes.figures.colours import shade
    from xai_epf.passes.figures.parameters import HOUR_STEP
    from xai_epf.passes.measures import table
    from xai_epf.passes.models.families import MODEL_OF

    for hours in _HOURS:
        found = table.rows(secondary, hours.measure, family, seed=None)
        found = found.sort_values("hour")
        panel.line(
            found["hour"].astype(int) + 1,
            found["value"],
            colour=shade(MODEL_OF[family], hours.shade),
        )
    panel.xticks(range(1, HOURS_PER_DAY + 1, HOUR_STEP))
    panel.title(labels.with_unit(family, found["unit"].iloc[0]))
