"""The colour of each family, shades of its model's, and the greys of a legend.

The greys are of a legend that crosses families, like that of a weighting, where a
family's colour would be read as that family.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from xai_epf.outside.matplotlib import Colour

# The colour of the comparison benchmarks, the floor and the copies: a grey, dark enough
# for the shades of the copies still to show.
_BENCHMARK_COLOUR = (64 / 255, 64 / 255, 64 / 255)

# The colour of each model. Its families take shades of it, in the order the model makes
# them, each closer to white than the previous one; those of a model of another's colour
# follow the shades of the other's.
_MODEL_COLOURS = {
    "dnn": (106 / 255, 66 / 255, 140 / 255),
    "elastic_net": (66 / 255, 131 / 255, 95 / 255),
    "lightgbm": (171 / 255, 97 / 255, 37 / 255),
    "floor": _BENCHMARK_COLOUR,
    "naive": _BENCHMARK_COLOUR,
}
# What each shade goes of the way to white that the previous one leaves.
_SHADE = 0.32

_LEGEND_GREY = (91 / 255, 91 / 255, 91 / 255)


def family_colours() -> "dict[str, Colour]":
    import collections

    from xai_epf.models.families import MODEL_OF

    taken = collections.Counter()
    found: dict[str, Colour] = {}
    for family, model in MODEL_OF.items():
        found[family] = shade(model, taken[_MODEL_COLOURS[model]])
        taken[_MODEL_COLOURS[model]] += 1
    return found


def shade(model: str, number: int) -> "Colour":
    return _lighter(_MODEL_COLOURS[model], number)


def grey(number: int) -> "Colour":
    return _lighter(_LEGEND_GREY, number)


def _lighter(colour: "Colour", number: int) -> "Colour":
    import numpy as np

    red, green, blue = 1 - (1 - np.array(colour)) * (1 - _SHADE) ** number
    return red, green, blue, 1.0
