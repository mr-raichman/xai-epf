"""How a figure is drawn and saved: matplotlib, with no window.

A drawing is the panels of one figure, drawn with the style `styled` sets. What it
hands up is what the figure means: the drawing and its panels are `_Drawing` and
`_Panel`, which hold the figure and its axes of matplotlib and hand out none.
"""

import itertools

import matplotlib
import numpy as np

# The engine without a window, chosen before `pyplot` is imported: whoever imports this
# module has it chosen.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import ScalarFormatter  # noqa: E402


def styled(settings):
    """Set the look of every figure drawn from now on, `{name: value}` as matplotlib's."""
    plt.rcParams.update(settings)


def sampled(name, start, stop, steps):
    """Return `steps` colours of the scale `name` of matplotlib, from `start` to `stop`.

    The two are positions in the scale, from 0 to 1.
    """
    return matplotlib.colormaps[name](np.linspace(start, stop, steps))


def scale(name, colours):
    """Make the scale of `colours`, from the first to the last, and return its `name`.

    It is registered: a panel takes it by its name.
    """
    matplotlib.colormaps.register(LinearSegmentedColormap.from_list(name, colours))
    return name


def drawing(rows, columns, size, count=None, sharex=False, sharey=False):
    """Return a drawing of `rows` by `columns` panels, `size` inches wide and high.

    The panels after the first `count` are hidden. A panel shares its numbers with the
    others of its column if `sharex`, or with those of its row if `sharey`.
    """
    figure, grid = plt.subplots(
        rows,
        columns,
        figsize=size,
        squeeze=False,
        sharex=sharex,
        sharey=sharey,
    )
    if count is not None:
        for axes in grid.flat[count:]:
            axes.set_visible(False)
    return _Drawing(figure, grid)


class _Numbers(ScalarFormatter):
    """The numbers of an axis, each written as `written` does."""

    def __init__(self, written):
        super().__init__()
        self._written = written

    def __call__(self, value, position=None):
        return self._written(super().__call__(value, position))


class _Drawing:
    """The panels of a figure, in rows, and what is written on all of them."""

    def __init__(self, figure, grid):
        self._figure, self._grid = figure, grid
        self._images = {}
        self.panels = [
            _Panel(axes, self._images, place) for place, axes in enumerate(grid.flat)
        ]

    def title(self, text):
        """Write `text` over the panels."""
        self._figure.suptitle(text)

    def xlabel(self, text, size):
        """Write `text`, `size` points high, under the panels."""
        self._figure.supxlabel(text, fontsize=size)

    def ylabel(self, text, size):
        """Write `text`, `size` points high, beside the panels."""
        self._figure.supylabel(text, fontsize=size)

    def label_once(self, xlabel, ylabel, size):
        """Write the title of each axis that panels share once, `size` points high.

        The one of each panel is erased. A panel with no visible one under it keeps its
        numbers, which a shared axis leaves only to the bottom row.
        """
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
        for row, column in itertools.product(
            range(grid.shape[0]), range(grid.shape[1])
        ):
            below = grid[row + 1 :, column]
            if grid[row, column].get_visible() and not any(
                one.get_visible() for one in below
            ):
                grid[row, column].tick_params(labelbottom=True)

    def colorbar(self, source, over, label, size, aspect, outline, colour):
        """Add the colour bar of the image drawn in the panel `source`, beside `over`.

        `over` is a panel or a list of them. The bar has `label`, `size` points high,
        as are its numbers, is `aspect` times longer than wide, and has an `outline` of
        that width, in `colour`.
        """
        axes = [
            self._grid.flat[self.panels.index(one)]
            for one in ([over] if isinstance(over, _Panel) else over)
        ]
        bar = self._figure.colorbar(
            self._images[self.panels.index(source)], ax=axes, aspect=aspect
        )
        bar.set_label(label, fontsize=size)
        bar.ax.tick_params(labelsize=size)
        bar.outline.set_linewidth(outline)
        bar.outline.set_edgecolor(colour)

    def legend(self, entries, place, columns):
        """Add a legend of `entries`, `(colour, text)`, in `columns`, at `place`."""
        self._figure.legend(
            handles=[Patch(facecolor=colour, label=text) for colour, text in entries],
            loc=place,
            ncols=columns,
        )

    def save(self, path, written):
        """Save the drawing to the file `path`, as SVG, and close it.

        The numbers of the axes of numbers are written as `written` does, as are those
        of a colour bar; an axis of dates or of names has its own format.
        """
        for axes in self._figure.axes:
            for axis in (axes.xaxis, axes.yaxis):
                if type(axis.get_major_formatter()) is ScalarFormatter:
                    axis.set_major_formatter(_Numbers(written))
        self._figure.savefig(path)
        plt.close(self._figure)


class _Panel:
    """A panel of a drawing: what is drawn on it, and how it is written on."""

    def __init__(self, axes, images, place):
        self._axes, self._images, self._place = axes, images, place

    def line(self, x, y, shape=None, **style):
        """Draw the line through the points `x`, `y`, marked as `shape` if it is given."""
        if shape is None:
            self._axes.plot(x, y, **style)
        else:
            self._axes.plot(x, y, shape, **style)

    def points(self, x, y, **style):
        """Draw the points `x`, `y`, which `colorbar` of the drawing may explain."""
        self._images[self._place] = self._axes.scatter(x, y, **style)

    def bars(self, positions, heights, **style):
        """Draw a bar of each of `heights` at its position."""
        self._axes.bar(positions, heights, **style)

    def histogram(self, values, **style):
        """Draw how many of `values` fall in each bin."""
        self._axes.hist(values, **style)

    def density(self, x, y, **style):
        """Draw how many of the points `x`, `y` fall in each bin, which `colorbar` explains."""
        self._images[self._place] = self._axes.hist2d(x, y, **style)[3]

    def vertical(self, x, **style):
        """Draw a line across the panel at `x`."""
        self._axes.axvline(x, **style)

    def horizontal(self, y, **style):
        """Draw a line across the panel at `y`."""
        self._axes.axhline(y, **style)

    def band(self, low, high, **style):
        """Draw a band across the panel, from `low` to `high`."""
        self._axes.axhspan(low, high, **style)

    def segment(self, y, left, right, **style):
        """Draw a line at `y`, from `left` to `right`."""
        self._axes.hlines(y, left, right, **style)

    def strokes(self, lines, colour, **style):
        """Draw each of `lines`, each its points, as a collection of one `colour`."""
        self._axes.add_collection(LineCollection(lines, colors=colour, **style))

    def violins(self, datasets, positions, widths, colours):
        """Draw the density of each of `datasets` at its position, in its colour."""
        drawn = self._axes.violinplot(
            datasets, positions, widths=widths, showextrema=False
        )
        for body, colour in zip(drawn["bodies"], colours, strict=True):
            body.set_facecolor(colour)
            body.set_edgecolor("none")
            body.set_alpha(1)

    def title(self, text):
        """Write `text` over the panel."""
        self._axes.set_title(text)

    def xlabel(self, text):
        """Write `text` under the panel."""
        self._axes.set_xlabel(text)

    def ylabel(self, text):
        """Write `text` beside the panel."""
        self._axes.set_ylabel(text)

    def xticks(self, positions, labels=None, **text):
        """Put numbers on the horizontal axis at `positions`, as `labels` if given."""
        self._axes.set_xticks(positions, labels, **text)

    def yticks(self, positions, labels=None, **text):
        """Put numbers on the vertical axis at `positions`, as `labels` if given."""
        self._axes.set_yticks(positions, labels, **text)

    def xlimits(self, low, high):
        """Show the horizontal axis from `low` to `high`."""
        self._axes.set_xlim(low, high)

    def ylimits(self, low, high):
        """Show the vertical axis from `low` to `high`."""
        self._axes.set_ylim(low, high)

    def symlog(self, linear_up_to):
        """Scale the vertical axis as the logarithm of a number above `linear_up_to`.

        Up to it, and its opposite, the scale is linear.
        """
        self._axes.set_yscale("symlog", linthresh=linear_up_to)
