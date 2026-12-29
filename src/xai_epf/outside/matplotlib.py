"""How a figure is drawn: Matplotlib.

A drawing is the panels of one figure, and it opens no window. What it takes and hands
up is the project's words alone: its marks are told by what they are and how they look.

A size is in points, unless it says inches, and a pattern is `"solid"` or `"dashed"`.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, override

import matplotlib as mpl
import numpy as np
from matplotlib.ticker import ScalarFormatter
from numpy.typing import ArrayLike

if TYPE_CHECKING:
    import datetime as dt

    from matplotlib.axes import Axes
    from matplotlib.cm import ScalarMappable
    from matplotlib.figure import Figure

# A colour's red, green and blue, from 0 to 1, and with a fourth number, its opacity.
type Colour = tuple[float, float, float] | tuple[float, float, float, float]


class Look(Protocol):
    """What every drawing looks like where a mark of it does not say otherwise.

    A scale is made by its name: `COUNT_SAMPLED` is one of Matplotlib's, from where to
    where it is taken and in how many steps, and `VALUE_COLOURS` are joined into one.
    `PANEL_GAP` is in mm.
    """

    FONT: str
    FALLBACK_FONT: str
    PANEL_TITLE_SIZE: float
    AXIS_TEXT_SIZE: float
    PANEL_TITLE_PLACE: str
    PANEL_GAP: float
    MM_PER_INCH: float
    DPI: int
    TEXT_COLOUR: Colour
    BACKGROUND: Colour
    COUNT_SCALE: str
    COUNT_SAMPLED: tuple[str, float, float, int]
    VALUE_SCALE: str
    VALUE_COLOURS: list[Colour]
    LINE_WIDTH: float
    MARKER_SIZE: float
    GRID_SHOWN: bool
    GRID_AXIS: str
    GRID_COLOUR: Colour
    GRID_WIDTH: float
    GRID_PATTERN: str
    FRAME_SIDES: tuple[str, ...]
    FRAME_COLOUR: Colour
    FRAME_WIDTH: float
    TICK_LENGTH: float
    TICK_WIDTH: float
    TICK_DIRECTION: str
    LEGEND_FRAME: bool
    SVG_TEXT_AS_PATHS: bool


_PATTERNS = {"solid": "-", "dashed": "--"}
# Over Matplotlib's own place of points, 1, and of lines, 2.
_ON_TOP = 3


def _given(**words: object) -> dict[str, Any]:
    """Leave to the look each word that is `None`."""
    return {name: value for name, value in words.items() if value is not None}


def _pattern(name: str | None) -> str | None:
    return None if name is None else _PATTERNS[name]


def set_look(look: Look) -> None:
    _make_scale(look.COUNT_SCALE, _sampled(*look.COUNT_SAMPLED))
    _make_scale(look.VALUE_SCALE, look.VALUE_COLOURS)
    panel_gap = look.PANEL_GAP / look.MM_PER_INCH
    mpl.rcParams.update(
        {
            "font.family": [look.FONT, look.FALLBACK_FONT],
            "text.color": look.TEXT_COLOUR,
            "axes.labelcolor": look.TEXT_COLOUR,
            "xtick.color": look.TEXT_COLOUR,
            "ytick.color": look.TEXT_COLOUR,
            "axes.labelsize": look.AXIS_TEXT_SIZE,
            "axes.titlesize": look.PANEL_TITLE_SIZE,
            "axes.titlelocation": look.PANEL_TITLE_PLACE,
            "figure.titlesize": look.PANEL_TITLE_SIZE,
            "xtick.labelsize": look.AXIS_TEXT_SIZE,
            "ytick.labelsize": look.AXIS_TEXT_SIZE,
            "legend.fontsize": look.AXIS_TEXT_SIZE,
            "legend.title_fontsize": look.AXIS_TEXT_SIZE,
            "legend.frameon": look.LEGEND_FRAME,
            "figure.facecolor": look.BACKGROUND,
            "axes.facecolor": look.BACKGROUND,
            "savefig.facecolor": look.BACKGROUND,
            "savefig.dpi": look.DPI,
            "svg.fonttype": "path" if look.SVG_TEXT_AS_PATHS else "none",
            # The formulas, like R² or σ, in the text's font.
            "mathtext.fontset": "custom",
            "mathtext.rm": look.FONT,
            "mathtext.it": f"{look.FONT}:italic",
            "mathtext.bf": f"{look.FONT}:bold",
            "mathtext.fallback": "stix",
            # Each number in full, without a common offset at the end of the axis.
            "axes.formatter.useoffset": False,
            "image.cmap": look.COUNT_SCALE,
            "lines.linewidth": look.LINE_WIDTH,
            "lines.markersize": look.MARKER_SIZE,
            "axes.grid": look.GRID_SHOWN,
            "axes.grid.axis": look.GRID_AXIS,
            "axes.axisbelow": True,
            "grid.color": look.GRID_COLOUR,
            "grid.linewidth": look.GRID_WIDTH,
            "grid.linestyle": _pattern(look.GRID_PATTERN),
            "axes.edgecolor": look.FRAME_COLOUR,
            "axes.linewidth": look.FRAME_WIDTH,
            "axes.spines.left": "left" in look.FRAME_SIDES,
            "axes.spines.right": "right" in look.FRAME_SIDES,
            "axes.spines.top": "top" in look.FRAME_SIDES,
            "axes.spines.bottom": "bottom" in look.FRAME_SIDES,
            "xtick.major.size": look.TICK_LENGTH,
            "ytick.major.size": look.TICK_LENGTH,
            "xtick.major.width": look.TICK_WIDTH,
            "ytick.major.width": look.TICK_WIDTH,
            "xtick.direction": look.TICK_DIRECTION,
            "ytick.direction": look.TICK_DIRECTION,
            # The panels aligned with one another.
            "figure.constrained_layout.use": True,
            "figure.constrained_layout.h_pad": panel_gap,
            "figure.constrained_layout.w_pad": panel_gap,
        }
    )


def _sampled(name: str, start: float, stop: float, steps: int) -> np.ndarray:
    """`start` and `stop` are positions in the scale, from 0 to 1."""
    return mpl.colormaps[name](np.linspace(start, stop, steps))


def _make_scale(name: str, colours: np.ndarray | Sequence[Colour]) -> None:
    from matplotlib.colors import LinearSegmentedColormap

    if name not in mpl.colormaps:
        mpl.colormaps.register(LinearSegmentedColormap.from_list(name, colours))


def drawing(
    rows: int,
    columns: int,
    size: tuple[float, float],
    count: int,
    *,
    shared_x: bool,
    shared_y: bool,
) -> "Drawing":
    """`size` is the width and the height, in inches.

    The numbers of a shared axis are left only to the bottom row, or the first column.
    """
    # Not `pyplot`, which keeps each figure until it is closed and may open a window.
    from matplotlib.figure import Figure

    figure = Figure(figsize=size)
    grid = figure.subplots(
        rows, columns, squeeze=False, sharex=shared_x, sharey=shared_y
    )
    for axes in grid.flat[count:]:
        axes.set_visible(False)
    return Drawing(figure, grid)


class _Numbers(ScalarFormatter):
    def __init__(self, written: Callable[[str], str]) -> None:
        super().__init__()
        self._written = written

    @override
    def __call__(self, x: float, pos: int | None = None) -> str:
        return self._written(super().__call__(x, pos))


@dataclass(eq=False)
class Drawing:
    _figure: "Figure"
    _grid: np.ndarray

    def __post_init__(self) -> None:
        self._images: dict[int, ScalarMappable] = {}
        self.panels = [
            Panel(axes, self._images, place)
            for place, axes in enumerate(self._grid.flat)
        ]

    def title(self, text: str) -> None:
        self._figure.suptitle(text)

    def xlabel(self, text: str, size: float) -> None:
        self._figure.supxlabel(text, fontsize=size)

    def ylabel(self, text: str, size: float) -> None:
        self._figure.supylabel(text, fontsize=size)

    def label_once(self, xlabel: str | None, ylabel: str | None, size: float) -> None:
        import itertools

        grid = self._grid
        for axes in grid.flat:
            if xlabel is not None:
                axes.set_xlabel("")
            if ylabel is not None:
                axes.set_ylabel("")
        if xlabel is not None:
            self.xlabel(xlabel, size)
        if ylabel is not None:
            self.ylabel(ylabel, size)
        # A shared axis leaves its numbers only to the bottom row, hidden panels or not.
        lowest = [
            [axes for axes in column if axes.get_visible()][-1:] for column in grid.T
        ]
        for axes in itertools.chain.from_iterable(lowest):
            axes.tick_params(labelbottom=True)

    def colorbar(
        self,
        source: "Panel",
        over: "Panel | list[Panel]",
        label: str,
        size: float,
        aspect: float,
        outline: float,
        colour: Colour,
    ) -> None:
        """Explain the last points or cells drawn in `source`.

        `aspect` is the bar's length over its thickness; `outline`, its border's width.
        """
        axes = [
            self._grid.flat[self.panels.index(one)]
            for one in ([over] if isinstance(over, Panel) else over)
        ]
        bar = self._figure.colorbar(
            self._images[self.panels.index(source)], ax=axes, aspect=aspect
        )
        bar.set_label(label, fontsize=size)
        bar.ax.tick_params(labelsize=size)
        bar.outline.set_linewidth(outline)
        bar.outline.set_edgecolor(colour)

    def legend(self, entries: list[tuple[Colour, str]], columns: int) -> None:
        from matplotlib.patches import Patch

        self._figure.legend(
            handles=[Patch(facecolor=colour, label=text) for colour, text in entries],
            loc="outside upper center",
            ncols=columns,
        )

    def svg(self, written: Callable[[str], str]) -> bytes:
        import io

        every = self._figure.axes
        for axis in [axes.xaxis for axes in every] + [axes.yaxis for axes in every]:
            # An axis of dates, of names or of logarithms has a formatter of its own.
            if type(axis.get_major_formatter()) is ScalarFormatter:
                axis.set_major_formatter(_Numbers(written))
        file = io.BytesIO()
        self._figure.savefig(file, format="svg")
        return file.getvalue()


@dataclass(eq=False)
class Panel:
    _axes: "Axes"
    _images: "dict[int, ScalarMappable]"
    _place: int

    def line(
        self,
        x: ArrayLike,
        y: ArrayLike,
        colour: Colour | None = None,
        width: float | None = None,
        opacity: float | None = None,
        pattern: str | None = None,
        dots: float | None = None,
        *,
        as_image: bool | None = None,
    ) -> None:
        """With `dots`, a size, each point has one; what is not given is the look's."""
        look = _given(
            color=colour,
            linewidth=width,
            alpha=opacity,
            linestyle=_pattern(pattern),
            markersize=dots,
            rasterized=as_image,
        )
        if dots is None:
            self._axes.plot(x, y, **look)
        else:
            self._axes.plot(x, y, "o-", **look)

    def dots(
        self,
        x: ArrayLike,
        y: ArrayLike,
        colour: Colour,
        size: float,
        opacity: float,
    ) -> None:
        """Draw the dots that a line through the points would have, and no line."""
        self._axes.plot(x, y, "o", color=colour, markersize=size, alpha=opacity)

    def points(
        self,
        x: ArrayLike,
        y: ArrayLike,
        colour: Colour | None = None,
        by_value: ArrayLike | None = None,
        scale: str | None = None,
        size: float | None = None,
        opacity: float | None = None,
        *,
        bordered: bool,
        on_top: bool,
        as_image: bool | None = None,
    ) -> None:
        """`size` is a diameter, and a `bordered` point has a border as wide as a line.

        `scale` names one of the look's, and what is not given is the look's.
        """
        look = _given(
            color=colour,
            c=by_value,
            cmap=scale,
            s=None if size is None else size**2,
            alpha=opacity,
            rasterized=as_image,
            zorder=_ON_TOP if on_top else None,
            linewidths=None if bordered else 0,
        )
        self._images[self._place] = self._axes.scatter(x, y, **look)

    def bars(
        self,
        positions: ArrayLike,
        heights: ArrayLike,
        colour: Colour,
        width: float,
    ) -> None:
        self._axes.bar(positions, heights, color=colour, width=width)

    def histogram(self, values: np.ndarray, bins: int, colour: Colour) -> None:
        self._axes.hist(values, bins=bins, color=colour)

    def density(
        self,
        x: np.ndarray,
        y: np.ndarray,
        edges: np.ndarray,
        least: float,
        most: float,
    ) -> None:
        """Leave empty a cell of fewer than `least` points; `edges` are of both axes."""
        self._images[self._place] = self._axes.hist2d(
            x,
            y,
            bins=edges,
            cmin=least,
            vmin=least,
            vmax=most,
            rasterized=True,
        )[3]

    def vertical(self, x: float, colour: Colour, width: float, pattern: str) -> None:
        self._axes.axvline(
            x, color=colour, linewidth=width, linestyle=_pattern(pattern)
        )

    def horizontal(self, y: float, colour: Colour, width: float, pattern: str) -> None:
        self._axes.axhline(
            y, color=colour, linewidth=width, linestyle=_pattern(pattern)
        )

    def band(
        self,
        low: float,
        high: float,
        colour: Colour,
        opacity: float,
        *,
        bordered: bool,
    ) -> None:
        look = _given(color=colour, alpha=opacity, linewidth=None if bordered else 0)
        self._axes.axhspan(low, high, **look)

    def segment(self, y: float, left: float, right: float, colour: Colour) -> None:
        self._axes.hlines(y, left, right, color=colour)

    def strokes(
        self,
        lines: list[np.ndarray],
        colour: Colour,
        width: float | None = None,
        opacity: float | None = None,
        *,
        as_image: bool | None = None,
    ) -> None:
        """Each line is its points, `(points, 2)`."""
        from matplotlib.collections import LineCollection

        look = _given(linewidth=width, alpha=opacity, rasterized=as_image)
        self._axes.add_collection(LineCollection(lines, colors=colour, **look))

    def violins(
        self,
        datasets: list[np.ndarray],
        positions: ArrayLike,
        widths: float,
        colours: list[Colour],
    ) -> None:
        self._axes.violinplot(
            datasets, positions, widths=widths, showextrema=False, facecolor=colours
        )

    def title(self, text: str) -> None:
        self._axes.set_title(text)

    def xlabel(self, text: str) -> None:
        self._axes.set_xlabel(text)

    def ylabel(self, text: str) -> None:
        self._axes.set_ylabel(text)

    def xticks(
        self,
        positions: ArrayLike,
        labels: list[str] | None = None,
        turned: float | None = None,
    ) -> None:
        """Turn the labels by `turned`, in degrees."""
        self._axes.set_xticks(positions, labels, **_given(rotation=turned))

    def yticks(self, positions: ArrayLike, labels: list[str] | None = None) -> None:
        self._axes.set_yticks(positions, labels)

    def xlimits(self, low: "float | dt.datetime", high: "float | dt.datetime") -> None:
        self._axes.set(xlim=(low, high))

    def ylimits(self, low: float, high: float) -> None:
        self._axes.set_ylim(low, high)

    def logarithmic(self, linear_up_to: float) -> None:
        """Up to `linear_up_to`, and its opposite, the scale is linear."""
        self._axes.set_yscale("symlog", linthresh=linear_up_to)
