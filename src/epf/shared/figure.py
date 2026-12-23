"""The look of every figure of the study, the one of the memoria it stands in.

The memoria gives its font, its text sizes, its width and the separators of its numbers;
the rest is chosen here: each colour, width and opacity, what a dense layer becomes, the
size of a figure and of its panels, and the file a figure is saved to.
"""

import numpy as np

from epf.outside import matplotlib


def _rgb(red, green, blue):
    """Torna el color dels tres canals, de 0 a 255, en els de 0 a 1 de les figures."""
    return (red / 255, green / 255, blue / 255)


# La lletra de tot el text de les figures, la de la memòria, i la que la substitueix on
# no hi és, que en vol tenir les mides: el text mesurat amb ella hi cap igual quan la
# memòria el posa en la primera.
_FONT = "Times New Roman"
_FALLBACK_FONT = "Liberation Serif"

# Mides del text, en punts, des de la del peu de figura de la memòria: el títol d'una
# figura o d'un panell, un punt per sota, i tot el text dels eixos, tres.
_CAPTION_SIZE = 12
_PANEL_HEADING_SIZE = _CAPTION_SIZE - 1
AXIS_TEXT_SIZE = _CAPTION_SIZE - 3

# `_PANEL_HEADING_PLACE`, "left", "center" o "right".
_PANEL_HEADING_PLACE = "center"

# L'amplada de tota figura, la de la caixa de text de la memòria, i l'espai al voltant
# de cada panell, en mm.
_WIDTH = 152
_PANEL_GAP = 1
_MM_PER_INCH = 25.4

# La resolució, en punts per polzada, de tot el que es desa com a imatge: un mapa, una
# barra de colors o una capa de més de `_DENSE_POINTS` punts.
_DPI = 300

TEXT_COLOUR = _rgb(0, 0, 0)
_BACKGROUND = _rgb(255, 255, 255)

# El color dels bancs de comparació, el sòl i les còpies: un gris, prou fosc perquè els
# tons de les còpies encara es vegin.
_BENCHMARK_COLOUR = _rgb(64, 64, 64)

# El color de cada model. Les seves famílies en prenen tons, en l'ordre en què el model
# les fa, cada una `_SHADE` més a prop del blanc que l'anterior; les d'un model del
# color d'un altre segueixen els tons de les de l'altre.
_MODEL_COLOURS = {
    "dnn": _rgb(106, 66, 140),
    "elastic_net": _rgb(66, 131, 95),
    "lightgbm": _rgb(171, 97, 37),
    "floor": _BENCHMARK_COLOUR,
    "naive": _BENCHMARK_COLOUR,
}
_SHADE = 0.32

# El color de tot el que no és d'una família, com les sèries del dataset, el blau de la
# UPC del llibre d'estil dels seus webs, i el que hi marca uns punts triats, més fosc
# perquè se'n distingeixin també per la claredat.
OTHER_COLOUR = _rgb(0, 123, 192)
MARK_COLOUR = _rgb(120, 20, 20)

# L'escala d'un recompte, de pocs a molts: magma, perceptualment uniforme (Crameri,
# Shephard i Heron, 2020), del seu 0.85, clar, al seu negre, perquè un recompte petit
# es vegi sobre el blanc. Les figures la prenen pel seu nom.
_SCALE = matplotlib.scale("count", matplotlib.sampled("magma", 0.85, 0, 256))

# L'escala del valor d'una sèrie als punts que pinta, de baix a dalt: la vermella i
# blava del beeswarm de SHAP (Lundberg i Lee, 2017), presa a cinc punts, perquè les
# figures no importen shap.
VALUE_SCALE = matplotlib.scale(
    "value",
    [
        _rgb(0, 139, 251),
        _rgb(75, 99, 227),
        _rgb(156, 35, 173),
        _rgb(224, 0, 133),
        _rgb(255, 0, 81),
    ],
)

# El gris d'on surten els tons d'una llegenda que travessa famílies, com la d'una
# ponderació, on el color d'una família es llegiria com ella.
_LEGEND_GREY = _rgb(91, 91, 91)

# Gruixos i llargades en punts, i opacitats de 0 a 1, que substitueixen la d'un color
# rgba. Una línia de referència és la que no és cap dada, com un ajust, un zero o un
# tall entre períodes.
_LINE_WIDTH = 0.75
_REFERENCE_WIDTH = 0.5
REFERENCE_COLOUR = _rgb(0, 0, 0)
_REFERENCE_PATTERN = "dashed"
MARKER_SIZE = 2
POINT_OPACITY = 0.5
BAND_OPACITY = 0.2

# L'amplada d'una barra, en fracció del lloc que té.
BAR_WIDTH = 0.7

# Un panell d'una fila per cosa, una barra o els punts d'una família, creix amb les
# seves files: el lloc de cada una, i el del títol, l'eix i les seves xifres, en mm.
_ROW_PITCH = 4.5
_ROW_PANEL_FRAME = 16

# `_GRID_AXIS`, "x", "y" o "both".
_GRID_SHOWN = True
_GRID_AXIS = "both"
_GRID_COLOUR = _rgb(221, 221, 221)
_GRID_WIDTH = 0.3
_GRID_PATTERN = "solid"

# Els costats del marc que es dibuixen.
_FRAME_SIDES = ("left", "bottom")
_FRAME_COLOUR = _rgb(0, 0, 0)
_FRAME_WIDTH = 0.5

# `_TICK_DIRECTION`, "out", "in" o "inout".
_TICK_LENGTH = 2
_TICK_WIDTH = 0.5
_TICK_DIRECTION = "out"

_LEGEND_FRAME = False

# La llargada de la barra de colors entre el seu gruix.
_COLORBAR_ASPECT = 30

# Les capes de més punts que aquests, denses, es desen com a imatge, a `_DPI`: com a
# vector, el SVG en guardaria un objecte per punt.
_DENSE_POINTS = 5000

# Una capa densa, com milers de dies superposats o les desenes de milers d'hores d'una
# sèrie, va més prima i, si les seves línies o els seus punts se superposen, més
# transparent: amb el gruix i la mida de sempre es tapen, i en surt una taca en lloc
# d'on se n'amunteguen més.
_DENSE_LINE_WIDTH = 0.2
_DENSE_MARKER_SIZE = 0.6
_DENSE_LINE_OPACITY = 0.15
_DENSE_POINT_OPACITY = 0.3

# El text de l'SVG com a traços, o, si no, com a text, que el PDF deixa seleccionar i
# cercar.
_SVG_TEXT_AS_PATHS = False

# Els separadors de les xifres, els de la memòria.
_DECIMAL_SEPARATOR = ","
_THOUSANDS_SEPARATOR = "."

# L'aspecte de tota figura, fet de les variables de dalt, pel nom amb què el pren
# `matplotlib.styled`: qui importa aquest mòdul ja el té.
_STYLE = {
    "font": [_FONT, _FALLBACK_FONT],
    "text_colour": TEXT_COLOUR,
    "axis_text_size": AXIS_TEXT_SIZE,
    "panel_title_size": _PANEL_HEADING_SIZE,
    "panel_title_place": _PANEL_HEADING_PLACE,
    "drawing_title_size": _PANEL_HEADING_SIZE,
    "legend_text_size": AXIS_TEXT_SIZE,
    "legend_frame": _LEGEND_FRAME,
    "background": _BACKGROUND,
    "image_resolution": _DPI,
    "svg_text_as_paths": _SVG_TEXT_AS_PATHS,
    # Les fórmules, com R² o σ, en la lletra del text.
    "formula_font": _FONT,
    # Cada xifra sencera, sense un desplaçament comú a l'extrem de l'eix.
    "common_offset": False,
    "scale": _SCALE,
    "line_width": _LINE_WIDTH,
    "dot_size": MARKER_SIZE,
    "grid": _GRID_SHOWN,
    "grid_axis": _GRID_AXIS,
    "grid_below": True,
    "grid_colour": _GRID_COLOUR,
    "grid_width": _GRID_WIDTH,
    "grid_pattern": _GRID_PATTERN,
    "frame_sides": _FRAME_SIDES,
    "frame_colour": _FRAME_COLOUR,
    "frame_width": _FRAME_WIDTH,
    "tick_length": _TICK_LENGTH,
    "tick_width": _TICK_WIDTH,
    "tick_direction": _TICK_DIRECTION,
    # Els panells alineats entre ells.
    "panel_gap": _PANEL_GAP / _MM_PER_INCH,
}
matplotlib.styled(**_STYLE)

# Com es dibuixa una línia de referència.
REFERENCE_LINE = {
    "colour": REFERENCE_COLOUR,
    "width": _REFERENCE_WIDTH,
    "pattern": _REFERENCE_PATTERN,
}


def _size(height):
    """Torna en polzades la mida d'una figura de `_WIDTH` mm i `height` mm d'alt."""
    return (_WIDTH / _MM_PER_INCH, height / _MM_PER_INCH)


def shade(model, number):
    """Torna el color de la família `number` d'un model, comptant des de zero.

    La primera pren el color del model, i cada una de les següents és `_SHADE` més a
    prop del blanc que l'anterior, amb la mateixa opacitat.
    """
    lighter = 1 - (1 - np.array(_MODEL_COLOURS[model])) * (1 - _SHADE) ** number
    return (*lighter, 1.0)


def family_colours(models):
    """Torna el color de cada família, pel seu nom.

    `models` dona les famílies de cada model, en ordre.
    """
    import collections

    taken = collections.Counter()
    found = {}
    for model, families in models.items():
        for family in families:
            found[family] = shade(model, taken[_MODEL_COLOURS[model]])
            taken[_MODEL_COLOURS[model]] += 1
    return found


def catalan(text):
    """Torna un nombre escrit amb punt decimal amb els separadors de la memòria.

    Agrupa les xifres enteres de tres en tres i escriu el signe menys, el de les xifres
    dels eixos, també en la mantissa i l'exponent d'un nombre en notació científica.
    Torna igual el que no és un nombre.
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


def colorbar(drawing, source, over, label):
    """Afegeix la barra de colors de les marques del panell `source` al costat de `over`.

    `over` és un panell, o una llista.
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


def line_style(count, overlapping):
    """Torna com es dibuixa una capa de línies de `count` punts en total.

    El gruix i si es desa com a imatge, per a `line` o `strokes`, i l'opacitat si les
    seves línies se superposen, `overlapping`.
    """
    dense = count > _DENSE_POINTS
    found = {
        "width": _DENSE_LINE_WIDTH if dense else _LINE_WIDTH,
        "as_image": dense,
    }
    if overlapping:
        found["opacity"] = _DENSE_LINE_OPACITY if dense else POINT_OPACITY
    return found


def point_style(count, coloured=False):
    """Torna com es dibuixa una capa de `count` punts, per a `points`.

    La mida, l'opacitat, cap vora, i si es desa com a imatge. Uns punts pintats pel seu
    valor, `coloured`, són opacs: transparents, el seu color ja no diria el valor.
    """
    dense = count > _DENSE_POINTS
    return {
        "size": _DENSE_MARKER_SIZE if dense else MARKER_SIZE,
        "opacity": 1 if coloured else _DENSE_POINT_OPACITY if dense else POINT_OPACITY,
        "bordered": False,
        "as_image": dense,
    }


def rows_height(count):
    """Torna en mm l'alçada d'un panell de `count` files."""
    return count * _ROW_PITCH + _ROW_PANEL_FRAME


def label_once(drawing, xlabel=None, ylabel=None):
    """Posa una sola vegada el títol de cada eix que comparteix una graella.

    Esborra el de cada panell. Un panell sense cap de visible a sota hi conserva les
    xifres, que un eix compartit deixa només a la fila de baix.
    """
    drawing.label_once(xlabel, ylabel, AXIS_TEXT_SIZE)


def grey(number):
    """Torna el gris `number` d'una llegenda, més clar com el to d'una família."""
    return (*(1 - (1 - np.array(_LEGEND_GREY)) * (1 - _SHADE) ** number), 1.0)


def canvas(rows, columns, height, shared_x=False, shared_y=False):
    """Torna una figura de `rows` files i `columns` columnes de panells, `height` mm d'alt.

    Els panells comparteixen els números de l'eix horitzontal, `shared_x`, o del
    vertical, `shared_y`.
    """
    return matplotlib.drawing(
        rows, columns, _size(height), shared_x=shared_x, shared_y=shared_y
    )


def panel_grid(count, per_row, aspect, shared_x=False, shared_y=False):
    """Torna una figura de `count` panells, `per_row` per fila.

    L'alçada de cada panell és `aspect` vegades la seva amplada, i els de la graella que
    passen de `count` s'amaguen. Els panells comparteixen els números de l'eix
    horitzontal, `shared_x`, o del vertical, `shared_y`.
    """
    import math

    rows = math.ceil(count / per_row)
    return matplotlib.drawing(
        rows,
        per_row,
        _size(rows * _WIDTH / per_row * aspect),
        count,
        shared_x=shared_x,
        shared_y=shared_y,
    )


def save(drawing, folder, name):
    """Desa una figura a `folder/<name>.svg` i la tanca.

    Hi posa els separadors de la memòria a les xifres dels eixos.
    """
    drawing.save(folder / f"{name}.svg", catalan)
