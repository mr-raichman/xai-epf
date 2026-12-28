"""How a figure is laid out and saved, and what a dense layer of it becomes."""

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from xai_epf.door import Door
from xai_epf.look import style
from xai_epf.look.style import Colour

if TYPE_CHECKING:
    from xai_epf.outside.matplotlib import Drawing, Panel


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
    height = rows * style.WIDTH / per_row * aspect
    return _drawing(rows, per_row, height, count, shared_x=shared_x, shared_y=shared_y)


def _drawing(
    rows: int,
    columns: int,
    height: float,
    count: int,
    *,
    shared_x: bool,
    shared_y: bool,
) -> "Drawing":
    from xai_epf.outside import matplotlib

    matplotlib.set_look()
    return matplotlib.drawing(
        rows,
        columns,
        (style.WIDTH / style.MM_PER_INCH, height / style.MM_PER_INCH),
        count,
        shared_x=shared_x,
        shared_y=shared_y,
    )


def rows_height(count: int) -> float:
    """Return in mm the height of a panel of `count` rows."""
    return count * style.ROW_PITCH + style.ROW_PANEL_FRAME


def draw_line(panel: "Panel", x: ArrayLike, y: np.ndarray, colour: Colour) -> None:
    """Draw a line through the points `x`, `y`, thin and as an image if it is dense."""
    dense = y.size > style.DENSE_POINTS
    width = style.DENSE_LINE_WIDTH if dense else style.LINE_WIDTH
    panel.line(x, y, colour=colour, width=width, as_image=dense)


def draw_strokes(panel: "Panel", lines: list[np.ndarray], colour: Colour) -> None:
    """Draw lines that overlap, each its points, `(points, 2)`.

    Transparent, and thin and as an image if they are dense.
    """
    dense = sum(map(len, lines)) > style.DENSE_POINTS
    panel.strokes(
        lines,
        colour,
        width=style.DENSE_LINE_WIDTH if dense else style.LINE_WIDTH,
        opacity=style.DENSE_LINE_OPACITY if dense else style.POINT_OPACITY,
        as_image=dense,
    )


def draw_points(panel: "Panel", x: ArrayLike, y: np.ndarray, colour: Colour) -> None:
    """Draw the points `x`, `y`, transparent, and small and as an image if dense."""
    dense = y.size > style.DENSE_POINTS
    panel.points(
        x,
        y,
        colour=colour,
        size=style.DENSE_MARKER_SIZE if dense else style.MARKER_SIZE,
        opacity=style.DENSE_POINT_OPACITY if dense else style.POINT_OPACITY,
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
    dense = y.size > style.DENSE_POINTS
    panel.points(
        x,
        y,
        by_value=values,
        scale=style.VALUE_SCALE,
        size=style.DENSE_MARKER_SIZE if dense else style.MARKER_SIZE,
        opacity=1,
        bordered=False,
        on_top=False,
        as_image=dense,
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
        size=style.AXIS_TEXT_SIZE,
        aspect=style.COLORBAR_ASPECT,
        outline=style.FRAME_WIDTH,
        colour=style.FRAME_COLOUR,
    )


def label_once(
    drawing: "Drawing",
    xlabel: tuple[str, str] | None,
    ylabel: tuple[str, str] | None,
) -> None:
    """Put only once the title of each axis that a grid of panels shares.

    Each one is `(title, unit)`, or `None`, that of an axis whose panels keep their own.
    """
    titles = [None if one is None else unit_label(*one) for one in (xlabel, ylabel)]
    drawing.label_once(*titles, style.AXIS_TEXT_SIZE)


def unit_label(label: str, unit: str) -> str:
    """Return an axis's title with its unit, `preu (EUR/MWh)`, or alone without one."""
    from xai_epf.units import UNITLESS

    return label if unit == UNITLESS else f"{label} ({unit})"


def save(door: Door, drawing: "Drawing", folder: Path, name: str) -> None:
    from xai_epf.look.digits import catalan

    door.write(folder / f"{name}.svg", drawing.svg(catalan))
