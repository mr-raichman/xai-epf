"""The rMAE of each family by hour, by year and by decile of the price."""

from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, NamedTuple

import pandas as pd

from xai_epf.look import style
from xai_epf.look.style import Colour
from xai_epf.passes.figures.parameters import HOUR_STEP
from xai_epf.passes.measures import table
from xai_epf.units import PRICE_UNITS, UNITLESS

if TYPE_CHECKING:
    from xai_epf.outside.matplotlib import Drawing, Panel

_PER_ROW = 3
# The height of a panel over its width.
_ASPECT = 0.8

# The characters the digits of an axis can have in all to lie flat; with more, they
# stand upright.
_LEVEL_CHARACTERS = 20


def _itself(_secondary: pd.DataFrame, place: int) -> str:
    return str(place)


def _decile_top(secondary: pd.DataFrame, decile: int) -> str:
    """Return the upper limit of a price decile, as the axis writes it."""
    from xai_epf.look.digits import catalan

    top = table.number(secondary, "price_decile_top", None, subject=str(decile))
    return catalan(f"{top:.0f}")


class _Breakdown(NamedTuple):
    """A breakdown of the rMAE, by the name of its figure.

    `key` is the column of the measure that says the part, whose place on the axis is
    `shift` more. The axis has its title and its unit, and writes one place in `step`,
    as `written` gives it.
    """

    name: str
    measure: str
    key: str
    axis: tuple[str, str]
    shift: int
    step: int
    written: Callable[[pd.DataFrame, int], str]


_BREAKDOWNS = (
    _Breakdown(
        "rmae_by_hour",
        "rmae",
        "hour",
        ("hora del dia", UNITLESS),
        # The hours from 1 to 24, as OMIE numbers them.
        shift=1,
        step=HOUR_STEP,
        written=_itself,
    ),
    _Breakdown(
        "rmae_by_year",
        "rmae_year",
        "subject",
        ("any", UNITLESS),
        shift=0,
        step=1,
        written=_itself,
    ),
    _Breakdown(
        "rmae_by_decile",
        "rmae_decile",
        "subject",
        ("límit superior del decil del preu real", PRICE_UNITS),
        shift=0,
        step=1,
        written=_decile_top,
    ),
)


def drawings(
    secondary: pd.DataFrame, complete: list[str], colours: dict[str, Colour]
) -> "Iterator[tuple[str, Drawing]]":
    """Yield the name and the drawing of each breakdown.

    A pass without the copy that divides the rMAE has none.
    """
    import functools

    for breakdown in _BREAKDOWNS:
        name, measure, key, axis, shift, step, written = breakdown
        shown = _placed(secondary, complete, measure, key, shift)
        if shown:
            places = sorted(set(next(iter(shown.values()))["place"]))[::step]
            texts = list(map(functools.partial(written, secondary), places))
            yield name, _drawing(shown, places, texts, axis, colours)


def _placed(
    secondary: pd.DataFrame, complete: list[str], measure: str, key: str, shift: int
) -> dict[str, pd.DataFrame]:
    """Return the rows of each family that has a breakdown, each with its `place`.

    That is what its column `key` says, `shift` more.
    """
    found = {
        family: table.rows(secondary, measure, family).dropna(subset=[key])
        for family in complete
    }
    return {
        family: rows.assign(place=rows[key].astype(int) + shift)
        for family, rows in found.items()
        if not rows.empty
    }


def _drawing(
    shown: dict[str, pd.DataFrame],
    places: list[int],
    texts: list[str],
    axis: tuple[str, str],
    colours: dict[str, Colour],
) -> "Drawing":
    """Return a panel per family, and a last one with the mean of each.

    Each has a line at 1, that of the copy that divides the rMAE. `places` are those the
    axis writes, each as its text.
    """
    from xai_epf.look import figure
    from xai_epf.passes.figures import labels

    drawing = figure.panel_grid(
        len(shown) + 1, _PER_ROW, _ASPECT, shared_x=True, shared_y=False
    )
    total = drawing.panels[len(shown)]
    for panel, (family, rows) in zip(drawing.panels, shown.items(), strict=False):
        _seeds(panel, total, rows, colours[family])
    labels.title(drawing.panels, shown)
    total.title("totes les famílies")
    turned = 90 if sum(map(len, texts)) > _LEVEL_CHARACTERS else 0
    for panel in drawing.panels[: len(shown) + 1]:
        panel.horizontal(1, **style.GUIDE_LINE)
        panel.xticks(places, texts, turned=turned)
    figure.label_once(drawing, axis, ("rMAE", UNITLESS))
    return drawing


def _seeds(panel: "Panel", total: "Panel", found: pd.DataFrame, colour: Colour) -> None:
    """Draw the rMAE of a family at each `place` of `found`.

    That of each seed, light, in `panel`, and their mean, solid, there and in `total`.
    """
    seeds = found[found["seed"].notna()].sort_values("place")
    for _, one in seeds.groupby("seed"):
        panel.line(
            one["place"],
            one["value"],
            colour=colour,
            opacity=style.BAND_OPACITY,
            dots=style.MARKER_SIZE,
        )
    mean = found[found["seed"].isna()].sort_values("place")
    for each in (panel, total):
        each.line(mean["place"], mean["value"], colour=colour, dots=style.MARKER_SIZE)
