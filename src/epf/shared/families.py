"""The families, in order, by the names `--family` takes, and the model of each."""

from collections.abc import Collection

# Each family, in the order they are run, shown and written everywhere, with the model
# that holds it.
MODEL_OF = {
    "dnn": "dnn",
    "elastic_net": "elastic_net",
    "lightgbm": "lightgbm",
    "date_probe": "lightgbm",
    "floor": "floor",
    "naive_similar_day": "naive",
    "naive_previous_week": "naive",
    "naive_previous_day": "naive",
}

EVERY = tuple(MODEL_OF)

# The families of each model, in order.
MODELS = {
    model: tuple(family for family in EVERY if MODEL_OF[family] == model)
    for model in dict.fromkeys(MODEL_OF.values())
}


def in_order(named: Collection[str]) -> list[str]:
    """Return the families of `named`, each once, in the order of all of them."""
    return [family for family in EVERY if family in named]
