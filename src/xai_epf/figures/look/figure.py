"""How a figure is laid out and saved, and what a dense layer of it becomes."""

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from xai_epf.door import Door
from xai_epf.figures.look import style
from xai_epf.figures.look.style import Colour

if TYPE_CHECKING:
    from xai_epf.outside.matplotlib import Drawing, Panel

_FILE = "{}.svg"


def canvas(rows: int, columns: int, height: float, *, shared_y: bool) -> "Drawing":
    """`height` is in mm."""
    return _drawing(
        rows, columns, height, rows * columns, shared_x=False, shared_y=shared_y
    )


def panel_grid(
    count: int, per_row: int, aspect: float, *, shared_x: bool, shared_y: bool
) -> "Drawing":
    """`aspect` is the height of each panel over its width."""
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
    """In mm."""
    return count * style.ROW_PITCH + style.ROW_PANEL_FRAME


def draw_line(panel: "Panel", x: ArrayLike, y: np.ndarray, colour: Colour) -> None:
    dense = y.size > style.DENSE_POINTS
    width = style.DENSE_LINE_WIDTH if dense else style.LINE_WIDTH
    panel.line(x, y, colour=colour, width=width, as_image=dense)


def draw_strokes(panel: "Panel", lines: list[np.ndarray], colour: Colour) -> None:
    """Each line is its points, `(points, 2)`."""
    dense = sum(map(len, lines)) > style.DENSE_POINTS
    panel.strokes(
        lines,
        colour,
        width=style.DENSE_LINE_WIDTH if dense else style.LINE_WIDTH,
        opacity=style.DENSE_LINE_OPACITY if dense else style.POINT_OPACITY,
        as_image=dense,
    )


def draw_points(panel: "Panel", x: ArrayLike, y: np.ndarray, colour: Colour) -> None:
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
    dense = y.size > style.DENSE_POINTS
    panel.points(
        x,
        y,
        by_value=values,
        scale=style.VALUE_SCALE,
        size=style.DENSE_MARKER_SIZE if dense else style.MARKER_SIZE,
        # Transparent, a colour would no longer say its value.
        opacity=1,
        bordered=False,
        on_top=False,
        as_image=dense,
    )


def colorbar(
    drawing: "Drawing", source: "Panel", over: "Panel | list[Panel]", label: str
) -> None:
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
    """Each label is `(title, unit)`, or `None` where the panels keep their own."""
    titles = [None if one is None else unit_label(*one) for one in (xlabel, ylabel)]
    drawing.label_once(*titles, style.AXIS_TEXT_SIZE)


def unit_label(label: str, unit: str) -> str:
    from xai_epf.inputs.units import UNITLESS

    return label if unit == UNITLESS else f"{label} ({unit})"


def save(door: Door, drawing: "Drawing", folder: Path, name: str) -> Path:
    from xai_epf.figures.look.digits import catalan

    path = folder / _FILE.format(name)
    door.write(path, drawing.svg(catalan))
    return path


def saved(door: Door, folder: Path, pattern: str) -> tuple[Path, ...]:
    """`pattern` is of the figures' names, of those in `folder` or below it."""
    return door.glob(folder, _FILE.format(pattern))
