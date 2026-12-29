"""The values of the look: each font, size, colour, width and opacity.

The thesis gives its font, its text sizes and its width; the rest is chosen here.
"""

from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from xai_epf.outside.matplotlib import Colour

# The thesis's, and the one that replaces it where it is not there, meant to have its
# sizes: the text measured with it fits the same when the thesis sets it in the first.
FONT: str = "Times New Roman"
FALLBACK_FONT: str = "Liberation Serif"

# In points, from the size of the thesis's figure caption.
_CAPTION_SIZE = 12
PANEL_TITLE_SIZE: float = _CAPTION_SIZE - 1
AXIS_TEXT_SIZE: float = _CAPTION_SIZE - 3

# "left", "center" or "right".
PANEL_TITLE_PLACE: str = "center"

# In mm: the width of every figure, that of the thesis's text box, and the space around
# each panel.
WIDTH = 152
PANEL_GAP: float = 1
MM_PER_INCH: float = 25.4

# Of all that is saved as an image: a map, a colour bar or a dense layer.
DPI: int = 300

TEXT_COLOUR: "Colour" = (0.0, 0.0, 0.0)
BACKGROUND: "Colour" = (1.0, 1.0, 1.0)

# The colour of all that is not a family's, like the dataset's series, the UPC blue of
# the style guide of its websites, and the one that marks some chosen points on it,
# darker so that they are told apart by lightness too.
OTHER_COLOUR = (0.0, 123 / 255, 192 / 255)
MARK_COLOUR = (120 / 255, 20 / 255, 20 / 255)

# The scale of a count, from few to many, by the name the figures take it by: magma,
# perceptually uniform (Crameri, Shephard and Heron, 2020), sampled from its 0.85,
# light, to its black, so that a small count shows on white.
COUNT_SCALE: str = "count"
COUNT_SAMPLED: tuple[str, float, float, int] = ("magma", 0.85, 0, 256)

# The scale of a series' value at the points it paints, from low to high, by its name:
# the red and blue of SHAP's beeswarm (Lundberg and Lee, 2017), taken at five points,
# because the figures do not import shap.
VALUE_SCALE: str = "value"
VALUE_COLOURS: "list[Colour]" = [
    (0.0, 139 / 255, 251 / 255),
    (75 / 255, 99 / 255, 227 / 255),
    (156 / 255, 35 / 255, 173 / 255),
    (224 / 255, 0.0, 133 / 255),
    (1.0, 0.0, 81 / 255),
]

# Thicknesses and lengths in points, and opacities from 0 to 1, which replace that of an
# rgba colour.
LINE_WIDTH: float = 0.75
MARKER_SIZE: float = 2
POINT_OPACITY = 0.5
BAND_OPACITY = 0.2

# A guide is a line that is no data, like a fit, a zero or a cut between periods.
GUIDE_COLOUR = (0.0, 0.0, 0.0)
_GUIDE_WIDTH = 0.5
_GUIDE_PATTERN = "dashed"


class _GuideLine(TypedDict):
    colour: "Colour"
    width: float
    pattern: str


# Its keys are the arguments of a panel's line.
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
GRID_SHOWN: bool = True
GRID_AXIS: str = "both"
GRID_COLOUR: "Colour" = (221 / 255, 221 / 255, 221 / 255)
GRID_WIDTH: float = 0.3
GRID_PATTERN: str = "solid"

FRAME_SIDES: tuple[str, ...] = ("left", "bottom")
FRAME_COLOUR: "Colour" = (0.0, 0.0, 0.0)
FRAME_WIDTH: float = 0.5

# `TICK_DIRECTION`, "out", "in" or "inout".
TICK_LENGTH: float = 2
TICK_WIDTH: float = 0.5
TICK_DIRECTION: str = "out"

LEGEND_FRAME: bool = False

# The length of the colour bar over its thickness.
COLORBAR_ASPECT = 30

# Layers of more points than these, dense, are saved as an image: as a vector, the SVG
# would keep an object per point.
DENSE_POINTS = 5000

# A dense layer, like the tens of thousands of hours of a series, goes thinner and, if
# its lines or its points overlap, more transparent: else they cover one another, and a
# blot comes out instead of where more of them pile up.
DENSE_LINE_WIDTH = 0.2
DENSE_MARKER_SIZE = 0.6
DENSE_LINE_OPACITY = 0.15
DENSE_POINT_OPACITY = 0.3

# As text, the PDF lets it be selected and searched.
SVG_TEXT_AS_PATHS: bool = False
