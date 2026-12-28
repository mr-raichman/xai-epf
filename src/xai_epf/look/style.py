"""The values of the look: each font, size, colour, width and opacity.

The thesis gives its font, its text sizes and its width; the rest is chosen here.
"""

from typing import TypedDict

# A colour's red, green and blue, from 0 to 1, and with a fourth number, its opacity.
type Colour = tuple[float, float, float] | tuple[float, float, float, float]

# The font of all the text of the figures, the thesis's, and the one that replaces it
# where it is not there, which is meant to have its sizes: the text measured with it
# fits the same when the thesis sets it in the first.
FONT = "Times New Roman"
FALLBACK_FONT = "Liberation Serif"

# Text sizes, in points, from that of the thesis's figure caption: the title of a figure
# or of a panel, one point below, and all the text of the axes, three.
_CAPTION_SIZE = 12
PANEL_TITLE_SIZE = _CAPTION_SIZE - 1
AXIS_TEXT_SIZE = _CAPTION_SIZE - 3

# "left", "center" or "right".
PANEL_TITLE_PLACE = "center"

# The width of every figure, that of the thesis's text box, and the space around each
# panel, in mm.
WIDTH = 152
PANEL_GAP = 1
MM_PER_INCH = 25.4

# The resolution, in dots per inch, of all that is saved as an image: a map, a colour
# bar or a layer of more than `DENSE_POINTS` points.
DPI = 300

# Each colour is written out of 255.
TEXT_COLOUR = (0.0, 0.0, 0.0)
BACKGROUND = (1.0, 1.0, 1.0)

# The colour of all that is not a family's, like the dataset's series, the UPC blue of
# the style guide of its websites, and the one that marks some chosen points on it,
# darker so that they are told apart by lightness too.
OTHER_COLOUR = (0.0, 123 / 255, 192 / 255)
MARK_COLOUR = (120 / 255, 20 / 255, 20 / 255)

# The scale of a count, from few to many, by the name the figures take it by: magma,
# perceptually uniform (Crameri, Shephard and Heron, 2020), sampled from its 0.85,
# light, to its black, so that a small count shows on white.
COUNT_SCALE = "count"
COUNT_SAMPLED = ("magma", 0.85, 0, 256)

# The scale of a series' value at the points it paints, from low to high, by its name:
# the red and blue of SHAP's beeswarm (Lundberg and Lee, 2017), taken at five points,
# because the figures do not import shap.
VALUE_SCALE = "value"
VALUE_COLOURS = [
    (0.0, 139 / 255, 251 / 255),
    (75 / 255, 99 / 255, 227 / 255),
    (156 / 255, 35 / 255, 173 / 255),
    (224 / 255, 0.0, 133 / 255),
    (1.0, 0.0, 81 / 255),
]

# Thicknesses and lengths in points, and opacities from 0 to 1, which replace that of an
# rgba colour.
LINE_WIDTH = 0.75
MARKER_SIZE = 2
POINT_OPACITY = 0.5
BAND_OPACITY = 0.2

# A guide is a line that is no data, like a fit, a zero or a cut between periods.
GUIDE_COLOUR = (0.0, 0.0, 0.0)
_GUIDE_WIDTH = 0.5
_GUIDE_PATTERN = "dashed"


class _GuideLine(TypedDict):
    colour: Colour
    width: float
    pattern: str


# The three together, as the line of a panel takes them.
GUIDE_LINE: _GuideLine = {
    "colour": GUIDE_COLOUR,
    "width": _GUIDE_WIDTH,
    "pattern": _GUIDE_PATTERN,
}

# The width of a bar, as a fraction of the place it has.
BAR_WIDTH = 0.7

# A panel of a row per thing, a bar or the points of a family, grows with its rows: the
# place of each one, and that of the title, the axis and its digits, in mm.
ROW_PITCH = 4.5
ROW_PANEL_FRAME = 16

# `GRID_AXIS`, "x", "y" or "both".
GRID_SHOWN = True
GRID_AXIS = "both"
GRID_COLOUR = (221 / 255, 221 / 255, 221 / 255)
GRID_WIDTH = 0.3
GRID_PATTERN = "solid"

# The sides of the frame that are drawn.
FRAME_SIDES = ("left", "bottom")
FRAME_COLOUR = (0.0, 0.0, 0.0)
FRAME_WIDTH = 0.5

# `TICK_DIRECTION`, "out", "in" or "inout".
TICK_LENGTH = 2
TICK_WIDTH = 0.5
TICK_DIRECTION = "out"

LEGEND_FRAME = False

# The length of the colour bar over its thickness.
COLORBAR_ASPECT = 30

# Layers of more points than these, dense, are saved as an image, at `DPI`: as a
# vector, the SVG would keep an object per point.
DENSE_POINTS = 5000

# A dense layer, like thousands of overlaid days or the tens of thousands of hours of a
# series, goes thinner and, if its lines or its points overlap, more transparent: with
# the usual thickness and size they cover one another, and a blot comes out instead of
# where more of them pile up.
DENSE_LINE_WIDTH = 0.2
DENSE_MARKER_SIZE = 0.6
DENSE_LINE_OPACITY = 0.15
DENSE_POINT_OPACITY = 0.3

# The SVG's text as strokes, or, if not, as text, which the PDF lets be selected and
# searched.
SVG_TEXT_AS_PATHS = False
