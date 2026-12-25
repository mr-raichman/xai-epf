"""How a figure is drawn and saved: matplotlib, with no window.

A drawing is the panels of one figure, drawn with the look `styled` sets. What it takes
and hands up is the project's words alone: the drawing and its panels are `Drawing` and
`Panel`, whose marks are told by what they are and how they look.

A size is in points, unless it says inches, and a pattern is `"solid"` or `"dashed"`.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, override

import matplotlib as mpl
import numpy as np
from matplotlib.ticker import ScalarFormatter
from numpy.typing import ArrayLike

from xai_epf.shared.colour import Colour

if TYPE_CHECKING:
    import datetime as dt

    from matplotlib.axes import Axes
    from matplotlib.cm import ScalarMappable
    from matplotlib.figure import Figure

_PATTERNS = {"solid": "-", "dashed": "--"}
# The place of what is drawn `on_top`: over lines and points, which take the ones below.
_ON_TOP = 3


def _given(**words: object) -> dict[str, Any]:
    """Return `words` without those that are `None`, which a mark leaves to the look."""
    return {name: value for name, value in words.items() if value is not None}


def _pattern(name: str | None) -> str | None:
    """Return `name`, a pattern of a line, as the library writes it, or none."""
    return None if name is None else _PATTERNS[name]


def styled(
    *,
    font: list[str],
    text_colour: Colour,
    axis_text_size: float,
    panel_title_size: float,
    panel_title_place: str,
    drawing_title_size: float,
    legend_text_size: float,
    legend_frame: bool,
    background: Colour,
    image_resolution: float,
    svg_text_as_paths: bool,
    formula_font: str,
    common_offset: bool,
    scale: str,
    line_width: float,
    dot_size: float,
    grid: bool,
    grid_axis: str,
    grid_below: bool,
    grid_colour: Colour,
    grid_width: float,
    grid_pattern: str,
    frame_sides: Sequence[str],
    frame_colour: Colour,
    frame_width: float,
    tick_length: float,
    tick_width: float,
    tick_direction: str,
    panel_gap: float,
) -> None:
    """Set the look of every figure drawn from now on.

    - `font`: the families of the text of a figure, the first it finds standing.
    - `text_colour`: all text, the numbers of an axis among it.
    - `axis_text_size`: the title and the numbers of an axis, in points.
    - `panel_title_size`, `panel_title_place`, `drawing_title_size`: the title of a
      panel and of the drawing; the place is `"left"`, `"center"` or `"right"`.
    - `legend_text_size`, `legend_frame`: a legend's text, and whether it is framed.
    - `background`: the colour behind all of a figure.
    - `image_resolution`: dots per inch of whatever is saved as an image in the file.
    - `svg_text_as_paths`: whether the text of a file is drawn as strokes and no more
      text, or kept as text.
    - `formula_font`: the font of formulas.
    - `common_offset`: whether the numbers of an axis hide a part they share.
    - `scale`: the name `scale` returned, which a mark painted by count or by value
      takes where it names none.
    - `line_width`, `dot_size`: of a line, and of a dot of a line, in points.
    - `grid`, `grid_axis`, `grid_below`, `grid_colour`, `grid_width`, `grid_pattern`:
      the grid, on the axes `"x"`, `"y"` or `"both"`, below what is drawn or not.
    - `frame_sides`, `frame_colour`, `frame_width`: the sides of a panel that have a
      line, among `"left"`, `"right"`, `"top"` and `"bottom"`, and that line.
    - `tick_length`, `tick_width`, `tick_direction`: of the marks on an axis; the
      direction is `"out"`, `"in"` or `"inout"`.
    - `panel_gap`: the room around each panel, in inches; the panels are aligned.
    """
    mpl.rcParams.update(
        {
            "font.family": font,
            "text.color": text_colour,
            "axes.labelcolor": text_colour,
            "xtick.color": text_colour,
            "ytick.color": text_colour,
            "axes.labelsize": axis_text_size,
            "axes.titlesize": panel_title_size,
            "axes.titlelocation": panel_title_place,
            "figure.titlesize": drawing_title_size,
            "xtick.labelsize": axis_text_size,
            "ytick.labelsize": axis_text_size,
            "legend.fontsize": legend_text_size,
            "legend.title_fontsize": legend_text_size,
            "legend.frameon": legend_frame,
            "figure.facecolor": background,
            "axes.facecolor": background,
            "savefig.facecolor": background,
            "savefig.dpi": image_resolution,
            "svg.fonttype": "path" if svg_text_as_paths else "none",
            "mathtext.fontset": "custom",
            "mathtext.rm": formula_font,
            "mathtext.it": f"{formula_font}:italic",
            "mathtext.bf": f"{formula_font}:bold",
            "mathtext.fallback": "stix",
            "axes.formatter.useoffset": common_offset,
            "image.cmap": scale,
            "lines.linewidth": line_width,
            "lines.markersize": dot_size,
            "axes.grid": grid,
            "axes.grid.axis": grid_axis,
            "axes.axisbelow": grid_below,
            "grid.color": grid_colour,
            "grid.linewidth": grid_width,
            "grid.linestyle": _pattern(grid_pattern),
            "axes.edgecolor": frame_colour,
            "axes.linewidth": frame_width,
            "axes.spines.left": "left" in frame_sides,
            "axes.spines.right": "right" in frame_sides,
            "axes.spines.top": "top" in frame_sides,
            "axes.spines.bottom": "bottom" in frame_sides,
            "xtick.major.size": tick_length,
            "ytick.major.size": tick_length,
            "xtick.major.width": tick_width,
            "ytick.major.width": tick_width,
            "xtick.direction": tick_direction,
            "ytick.direction": tick_direction,
            "figure.constrained_layout.use": True,
            "figure.constrained_layout.h_pad": panel_gap,
            "figure.constrained_layout.w_pad": panel_gap,
        }
    )


def sampled(name: str, start: float, stop: float, steps: int) -> np.ndarray:
    """Return `steps` colours of the scale `name`, from `start` to `stop`.

    The two are positions in the scale, from 0 to 1.
    """
    return mpl.colormaps[name](np.linspace(start, stop, steps))


def scale(name: str, colours: np.ndarray | Sequence[Colour]) -> None:
    """Make the scale of `colours`, from the first to the last, which a mark names.

    One already made with the same name stays as it is.
    """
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
    """Return a drawing of `rows` by `columns` panels, `size` inches wide and high.

    The panels after the first `count` are hidden. Each panel has the same range on the
    horizontal axis if `shared_x`, and on the vertical if `shared_y`, and the numbers
    of a shared axis are left only to the bottom row, or the first column.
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
    """The numbers of an axis, each written as `written` does."""

    def __init__(self, written: Callable[[str], str]) -> None:
        super().__init__()
        self._written = written

    @override
    def __call__(self, x: float, pos: int | None = None) -> str:
        return self._written(super().__call__(x, pos))


@dataclass(eq=False)
class Drawing:
    """The panels of a figure, in rows, and what is written on all of them."""

    _figure: "Figure"
    _grid: np.ndarray

    def __post_init__(self) -> None:
        self._images: dict[int, ScalarMappable] = {}
        self.panels = [
            Panel(axes, self._images, place)
            for place, axes in enumerate(self._grid.flat)
        ]

    def title(self, text: str) -> None:
        """Write `text` over the panels."""
        self._figure.suptitle(text)

    def xlabel(self, text: str, size: float) -> None:
        """Write `text`, `size` points high, under the panels."""
        self._figure.supxlabel(text, fontsize=size)

    def ylabel(self, text: str, size: float) -> None:
        """Write `text`, `size` points high, beside the panels."""
        self._figure.supylabel(text, fontsize=size)

    def label_once(self, xlabel: str | None, ylabel: str | None, size: float) -> None:
        """Write the title of each axis that panels share once, `size` points high.

        The one of each panel is erased. A panel with no visible one under it keeps its
        numbers, which a shared axis leaves only to the bottom row.
        """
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
        """Add the colour bar of the marks drawn in the panel `source`, beside `over`.

        `over` is a panel or a list of them. The bar has `label`, `size` points high,
        as are its numbers, is `aspect` times longer than wide, and has an `outline` of
        that width, in `colour`. The marks are those of the last `points` or `density`
        of `source`.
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
        """Add over the panels a legend of `entries`, `(colour, text)`, in `columns`."""
        from matplotlib.patches import Patch

        self._figure.legend(
            handles=[Patch(facecolor=colour, label=text) for colour, text in entries],
            loc="outside upper center",
            ncols=columns,
        )

    def svg(self, written: Callable[[str], str]) -> bytes:
        """Return the drawing as an SVG file holds it.

        The numbers of the axes of numbers are written as `written` does, as are those
        of a colour bar; an axis of dates or of names has its own format.
        """
        from xai_epf.outside import io

        every = self._figure.axes
        for axis in [axes.xaxis for axes in every] + [axes.yaxis for axes in every]:
            if type(axis.get_major_formatter()) is ScalarFormatter:
                axis.set_major_formatter(_Numbers(written))
        return io.written(lambda file: self._figure.savefig(file, format="svg"))


@dataclass(eq=False)
class Panel:
    """A panel of a drawing: what is drawn on it, and how it is written on."""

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
        """Draw the line through the points `x`, `y`.

        What is not given is the look's. With `dots`, a size, each point has a dot of
        it. With `as_image`, it is saved as an image and no more strokes.
        """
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
        """Draw the dots a line through the points `x`, `y` would have, and no line."""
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
        """Draw the points `x`, `y`, which `colorbar` of the drawing may explain.

        They are of one `colour`, or painted by their `by_value`, a number each, on the
        scale named `scale`, which the function `scale` made. The `size` is the diameter
        of each, in points; a `bordered` one has a border as wide as a line. With
        `on_top`, they are over the lines drawn in the panel. What is not given is the
        look's.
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
        """Draw a bar of each of `heights` at its position, of `width` and `colour`."""
        self._axes.bar(positions, heights, color=colour, width=width)

    def histogram(self, values: np.ndarray, bins: int, colour: Colour) -> None:
        """Draw how many of `values` fall in each of `bins`, of `colour`."""
        self._axes.hist(values, bins=bins, color=colour)

    def density(
        self,
        x: np.ndarray,
        y: np.ndarray,
        edges: np.ndarray,
        least: float,
        most: float,
    ) -> None:
        """Draw how many points `x`, `y` fall in each cell, which `colorbar` explains.

        The cells are between `edges` on each axis. One with fewer than `least` is left
        empty, and the scale of colour goes from `least` to `most`, as an image.
        """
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
        """Draw a line across the panel at `x`."""
        self._axes.axvline(
            x, color=colour, linewidth=width, linestyle=_pattern(pattern)
        )

    def horizontal(self, y: float, colour: Colour, width: float, pattern: str) -> None:
        """Draw a line across the panel at `y`."""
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
        """Draw a band across the panel, from `low` to `high`."""
        look = _given(color=colour, alpha=opacity, linewidth=None if bordered else 0)
        self._axes.axhspan(low, high, **look)

    def segment(self, y: float, left: float, right: float, colour: Colour) -> None:
        """Draw a line at `y`, from `left` to `right`, of `colour`."""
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
        """Draw each of `lines`, each its points, as a collection of one `colour`."""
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
        """Draw the density of each of `datasets` at its position, in its colour."""
        self._axes.violinplot(
            datasets, positions, widths=widths, showextrema=False, facecolor=colours
        )

    def title(self, text: str) -> None:
        """Write `text` over the panel."""
        self._axes.set_title(text)

    def xlabel(self, text: str) -> None:
        """Write `text` under the panel."""
        self._axes.set_xlabel(text)

    def ylabel(self, text: str) -> None:
        """Write `text` beside the panel."""
        self._axes.set_ylabel(text)

    def xticks(
        self,
        positions: ArrayLike,
        labels: list[str] | None = None,
        turned: float | None = None,
    ) -> None:
        """Put numbers on the horizontal axis at `positions`, as `labels` if given.

        With `turned`, in degrees, they are written at that angle.
        """
        self._axes.set_xticks(positions, labels, **_given(rotation=turned))

    def yticks(self, positions: ArrayLike, labels: list[str] | None = None) -> None:
        """Put numbers on the vertical axis at `positions`, as `labels` if given."""
        self._axes.set_yticks(positions, labels)

    def xlimits(self, low: "float | dt.datetime", high: "float | dt.datetime") -> None:
        """Show the horizontal axis from `low` to `high`."""
        self._axes.set(xlim=(low, high))

    def ylimits(self, low: float, high: float) -> None:
        """Show the vertical axis from `low` to `high`."""
        self._axes.set_ylim(low, high)

    def logarithmic(self, linear_up_to: float) -> None:
        """Scale the vertical axis as the logarithm of a number above `linear_up_to`.

        Up to it, and its opposite, the scale is linear.
        """
        self._axes.set_yscale("symlog", linthresh=linear_up_to)
