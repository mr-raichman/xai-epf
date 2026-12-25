"""The look of every figure of the study, the one of the thesis it stands in.

The thesis gives its font, its text sizes, its width and the separators of its numbers;
the rest is chosen here: each colour, width and opacity, what a dense layer becomes, the
size of a figure and of its panels, and the file a figure is saved to.
"""

from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

import numpy as np
from numpy.typing import ArrayLike

from xai_epf.door import Door
from xai_epf.shared.colour import Colour

if TYPE_CHECKING:
    from xai_epf.outside.matplotlib import Drawing, Panel

# The font of all the text of the figures, the thesis's, and the one that replaces it
# where it is not there, which is meant to have its sizes: the text measured with it
# fits the same when the thesis sets it in the first.
_FONT = "Times New Roman"
_FALLBACK_FONT = "Liberation Serif"

# Text sizes, in points, from that of the thesis's figure caption: the title of a figure
# or of a panel, one point below, and all the text of the axes, three.
_CAPTION_SIZE = 12
_PANEL_HEADING_SIZE = _CAPTION_SIZE - 1
AXIS_TEXT_SIZE = _CAPTION_SIZE - 3

# `_PANEL_HEADING_PLACE`, "left", "center" or "right".
_PANEL_HEADING_PLACE = "center"

# The width of every figure, that of the thesis's text box, and the space around each
# panel, in mm.
_WIDTH = 152
_PANEL_GAP = 1
_MM_PER_INCH = 25.4

# The resolution, in dots per inch, of all that is saved as an image: a map, a colour
# bar or a layer of more than `_DENSE_POINTS` points.
_DPI = 300

# Each colour is its red, its green and its blue, from 0 to 1, written out of 255.
TEXT_COLOUR = (0.0, 0.0, 0.0)
_BACKGROUND = (1.0, 1.0, 1.0)

# The colour of the comparison benchmarks, the floor and the copies: a grey, dark enough
# for the shades of the copies still to show.
_BENCHMARK_COLOUR = (64 / 255, 64 / 255, 64 / 255)

# The colour of each model. Its families take shades of it, in the order the model makes
# them, each `_SHADE` closer to white than the previous one; those of a model of
# another's colour follow the shades of the other's.
_MODEL_COLOURS = {
    "dnn": (106 / 255, 66 / 255, 140 / 255),
    "elastic_net": (66 / 255, 131 / 255, 95 / 255),
    "lightgbm": (171 / 255, 97 / 255, 37 / 255),
    "floor": _BENCHMARK_COLOUR,
    "naive": _BENCHMARK_COLOUR,
}
_SHADE = 0.32

# The colour of all that is not a family's, like the dataset's series, the UPC blue of
# the style guide of its websites, and the one that marks some chosen points on it,
# darker so that they are told apart by lightness too.
OTHER_COLOUR = (0.0, 123 / 255, 192 / 255)
MARK_COLOUR = (120 / 255, 20 / 255, 20 / 255)

# The scale of a count, from few to many, by the name the figures take it by: magma,
# perceptually uniform (Crameri, Shephard and Heron, 2020), sampled from its 0.85,
# light, to its black, so that a small count shows on white.
_COUNT_SCALE = "count"
_COUNT_SAMPLED = ("magma", 0.85, 0, 256)

# The scale of a series' value at the points it paints, from low to high, by its name:
# the red and blue of SHAP's beeswarm (Lundberg and Lee, 2017), taken at five points,
# because the figures do not import shap.
VALUE_SCALE = "value"
_VALUE_COLOURS = [
    (0.0, 139 / 255, 251 / 255),
    (75 / 255, 99 / 255, 227 / 255),
    (156 / 255, 35 / 255, 173 / 255),
    (224 / 255, 0.0, 133 / 255),
    (1.0, 0.0, 81 / 255),
]

# The grey the shades of a legend that crosses families come from, like that of a
# weighting, where a family's colour would be read as that family.
_LEGEND_GREY = (91 / 255, 91 / 255, 91 / 255)

# Thicknesses and lengths in points, and opacities from 0 to 1, which replace that of an
# rgba colour. A reference line is one that is no data, like a fit, a zero or a cut
# between periods.
_LINE_WIDTH = 0.75
_REFERENCE_WIDTH = 0.5
REFERENCE_COLOUR = (0.0, 0.0, 0.0)
_REFERENCE_PATTERN = "dashed"
MARKER_SIZE = 2
POINT_OPACITY = 0.5
BAND_OPACITY = 0.2

# The width of a bar, as a fraction of the place it has.
BAR_WIDTH = 0.7

# A panel of a row per thing, a bar or the points of a family, grows with its rows: the
# place of each one, and that of the title, the axis and its digits, in mm.
_ROW_PITCH = 4.5
_ROW_PANEL_FRAME = 16

# `_GRID_AXIS`, "x", "y" or "both".
_GRID_SHOWN = True
_GRID_AXIS = "both"
_GRID_COLOUR = (221 / 255, 221 / 255, 221 / 255)
_GRID_WIDTH = 0.3
_GRID_PATTERN = "solid"

# The sides of the frame that are drawn.
_FRAME_SIDES = ("left", "bottom")
_FRAME_COLOUR = (0.0, 0.0, 0.0)
_FRAME_WIDTH = 0.5

# `_TICK_DIRECTION`, "out", "in" or "inout".
_TICK_LENGTH = 2
_TICK_WIDTH = 0.5
_TICK_DIRECTION = "out"

_LEGEND_FRAME = False

# The length of the colour bar over its thickness.
_COLORBAR_ASPECT = 30

# Layers of more points than these, dense, are saved as an image, at `_DPI`: as a
# vector, the SVG would keep an object per point.
_DENSE_POINTS = 5000

# A dense layer, like thousands of overlaid days or the tens of thousands of hours of a
# series, goes thinner and, if its lines or its points overlap, more transparent: with
# the usual thickness and size they cover one another, and a blot comes out instead of
# where more of them pile up.
_DENSE_LINE_WIDTH = 0.2
_DENSE_MARKER_SIZE = 0.6
_DENSE_LINE_OPACITY = 0.15
_DENSE_POINT_OPACITY = 0.3

# The SVG's text as strokes, or, if not, as text, which the PDF lets be selected and
# searched.
_SVG_TEXT_AS_PATHS = False

# The separators of the digits, the thesis's.
_DECIMAL_SEPARATOR = ","
_THOUSANDS_SEPARATOR = "."


class _ReferenceLine(TypedDict):
    colour: Colour
    width: float
    pattern: str


# How a reference line is drawn.
REFERENCE_LINE: _ReferenceLine = {
    "colour": REFERENCE_COLOUR,
    "width": _REFERENCE_WIDTH,
    "pattern": _REFERENCE_PATTERN,
}


def _set_look() -> None:
    """Set the look of every figure, made of the variables above."""
    from xai_epf.outside import matplotlib

    matplotlib.scale(_COUNT_SCALE, matplotlib.sampled(*_COUNT_SAMPLED))
    matplotlib.scale(VALUE_SCALE, _VALUE_COLOURS)
    matplotlib.styled(
        font=[_FONT, _FALLBACK_FONT],
        text_colour=TEXT_COLOUR,
        axis_text_size=AXIS_TEXT_SIZE,
        panel_title_size=_PANEL_HEADING_SIZE,
        panel_title_place=_PANEL_HEADING_PLACE,
        drawing_title_size=_PANEL_HEADING_SIZE,
        legend_text_size=AXIS_TEXT_SIZE,
        legend_frame=_LEGEND_FRAME,
        background=_BACKGROUND,
        image_resolution=_DPI,
        svg_text_as_paths=_SVG_TEXT_AS_PATHS,
        # The formulas, like R² or σ, in the text's font.
        formula_font=_FONT,
        # Each number in full, without a common offset at the end of the axis.
        common_offset=False,
        scale=_COUNT_SCALE,
        line_width=_LINE_WIDTH,
        dot_size=MARKER_SIZE,
        grid=_GRID_SHOWN,
        grid_axis=_GRID_AXIS,
        grid_below=True,
        grid_colour=_GRID_COLOUR,
        grid_width=_GRID_WIDTH,
        grid_pattern=_GRID_PATTERN,
        frame_sides=_FRAME_SIDES,
        frame_colour=_FRAME_COLOUR,
        frame_width=_FRAME_WIDTH,
        tick_length=_TICK_LENGTH,
        tick_width=_TICK_WIDTH,
        tick_direction=_TICK_DIRECTION,
        # The panels aligned with one another.
        panel_gap=_PANEL_GAP / _MM_PER_INCH,
    )


def _drawing(
    rows: int,
    columns: int,
    height: float,
    count: int,
    *,
    shared_x: bool,
    shared_y: bool,
) -> "Drawing":
    """Return a figure of `count` panels in a grid, `height` mm high, with the look.

    The panels share the numbers of the horizontal axis, `shared_x`, or of the vertical,
    `shared_y`.
    """
    from xai_epf.outside import matplotlib

    _set_look()
    return matplotlib.drawing(
        rows,
        columns,
        (_WIDTH / _MM_PER_INCH, height / _MM_PER_INCH),
        count,
        shared_x=shared_x,
        shared_y=shared_y,
    )


def _lighter(colour: Colour, number: int) -> Colour:
    """Return a colour `number` times `_SHADE` closer to white, opaque."""
    red, green, blue = 1 - (1 - np.array(colour)) * (1 - _SHADE) ** number
    return red, green, blue, 1.0


def shade(model: str, number: int) -> Colour:
    """Return the colour of the family `number` of a model, counting from zero.

    The first takes the model's colour, and each of the following ones is `_SHADE`
    closer to white than the previous one, with the same opacity.
    """
    return _lighter(_MODEL_COLOURS[model], number)


def family_colours(model_of: dict[str, str]) -> dict[str, Colour]:
    """Return the colour of each family, by its name.

    `model_of` gives the model of each family, in the families' order.
    """
    import collections

    taken = collections.Counter()
    found: dict[str, Colour] = {}
    for family, model in model_of.items():
        found[family] = shade(model, taken[_MODEL_COLOURS[model]])
        taken[_MODEL_COLOURS[model]] += 1
    return found


def catalan(text: str) -> str:
    """Return a number written with a decimal point with the thesis's separators.

    It groups the integer digits in threes and writes the minus sign, that of the axes'
    digits, also in the mantissa and the exponent of a number in scientific notation. It
    returns as it is what is not a number.
    """
    mantissa, marker, exponent = text.partition("e")
    if marker and exponent.lstrip("+-").isdigit():
        return catalan(mantissa) + marker + catalan(exponent)
    negative = text[:1] in ("-", "\N{MINUS SIGN}")
    whole, point, decimals = text[negative:].partition(".")
    if not whole.isdigit() or (point and not decimals.isdigit()):
        return text
    groups = [whole[max(0, end - 3) : end] for end in range(len(whole), 0, -3)]
    return (
        ("\N{MINUS SIGN}" if negative else "")
        + _THOUSANDS_SEPARATOR.join(reversed(groups))
        + (_DECIMAL_SEPARATOR + decimals if point else "")
    )


def colorbar(
    drawing: "Drawing", source: "Panel", over: "Panel | list[Panel]", label: str
) -> None:
    """Add the colour bar of the markers of the panel `source` beside `over`.

    `over` is a panel, or a list.
    """
    drawing.colorbar(
        source,
        over,
        label,
        size=AXIS_TEXT_SIZE,
        aspect=_COLORBAR_ASPECT,
        outline=_FRAME_WIDTH,
        colour=_FRAME_COLOUR,
    )


def draw_line(panel: "Panel", x: ArrayLike, y: np.ndarray, colour: Colour) -> None:
    """Draw a line through the points `x`, `y`, thin and as an image if it is dense."""
    dense = y.size > _DENSE_POINTS
    width = _DENSE_LINE_WIDTH if dense else _LINE_WIDTH
    panel.line(x, y, colour=colour, width=width, as_image=dense)


def draw_strokes(panel: "Panel", lines: list[np.ndarray], colour: Colour) -> None:
    """Draw lines that overlap, each its points, `(points, 2)`.

    Transparent, and thin and as an image if they are dense.
    """
    dense = sum(map(len, lines)) > _DENSE_POINTS
    panel.strokes(
        lines,
        colour,
        width=_DENSE_LINE_WIDTH if dense else _LINE_WIDTH,
        opacity=_DENSE_LINE_OPACITY if dense else POINT_OPACITY,
        as_image=dense,
    )


def draw_points(panel: "Panel", x: ArrayLike, y: np.ndarray, colour: Colour) -> None:
    """Draw the points `x`, `y`, transparent, and small and as an image if dense."""
    dense = y.size > _DENSE_POINTS
    panel.points(
        x,
        y,
        colour=colour,
        size=_DENSE_MARKER_SIZE if dense else MARKER_SIZE,
        opacity=_DENSE_POINT_OPACITY if dense else POINT_OPACITY,
        bordered=False,
        on_top=False,
        as_image=dense,
    )


def draw_painted_points(
    panel: "Panel", x: ArrayLike, y: np.ndarray, values: np.ndarray
) -> None:
    """Draw the points `x`, `y`, painted by `values`, small and as an image if dense.

    They are opaque: transparent, their colour would no longer say the value.
    """
    dense = y.size > _DENSE_POINTS
    panel.points(
        x,
        y,
        by_value=values,
        scale=VALUE_SCALE,
        size=_DENSE_MARKER_SIZE if dense else MARKER_SIZE,
        opacity=1,
        bordered=False,
        on_top=False,
        as_image=dense,
    )


def rows_height(count: int) -> float:
    """Return in mm the height of a panel of `count` rows."""
    return count * _ROW_PITCH + _ROW_PANEL_FRAME


def label_once(
    drawing: "Drawing",
    xlabel: tuple[str, str] | None,
    ylabel: tuple[str, str] | None,
) -> None:
    """Put only once the title of each axis that a grid of panels shares.

    Each one is `(title, unit)`, written as `unit_label` does, or `None`, that of an
    axis whose panels keep their own. It deletes that of each panel. A panel with none
    visible below it keeps its digits there, which a shared axis leaves only on the
    bottom row.
    """
    from xai_epf.shared.look.unit_label import unit_label

    titles = [None if one is None else unit_label(*one) for one in (xlabel, ylabel)]
    drawing.label_once(*titles, AXIS_TEXT_SIZE)


def grey(number: int) -> Colour:
    """Return the grey `number` of a legend, lighter as a family's shade is."""
    return _lighter(_LEGEND_GREY, number)


def canvas(rows: int, columns: int, height: float, *, shared_y: bool) -> "Drawing":
    """Return a figure of `rows` rows and `columns` columns of panels, `height` mm high.

    The panels share the numbers of the vertical axis if `shared_y`, and never those of
    the horizontal.
    """
    return _drawing(
        rows, columns, height, rows * columns, shared_x=False, shared_y=shared_y
    )


def panel_grid(
    count: int, per_row: int, aspect: float, *, shared_x: bool, shared_y: bool
) -> "Drawing":
    """Return a figure of `count` panels, `per_row` per row.

    The height of each panel is `aspect` times its width, and those of the grid of
    panels past `count` are hidden. The panels share the numbers of the horizontal axis,
    `shared_x`, or of the vertical, `shared_y`.
    """
    import math

    rows = math.ceil(count / per_row)
    height = rows * _WIDTH / per_row * aspect
    return _drawing(rows, per_row, height, count, shared_x=shared_x, shared_y=shared_y)


def save(door: Door, drawing: "Drawing", folder: Path, name: str) -> None:
    """Save a figure in `folder/<name>.svg`.

    It puts the thesis's separators on the digits of the axes.
    """
    door.write(folder / f"{name}.svg", drawing.svg(catalan))
