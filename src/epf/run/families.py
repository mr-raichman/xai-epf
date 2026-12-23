"""Les famílies, pels noms que pren `--family`, i quan una passada és acabada."""

from epf import paths
from epf.outside import json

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


def recorded(folder):
    """Torna el pla del registre d'una família, o `None` si encara no en té.

    El pla són les configuracions de cada seed.
    """
    path = folder / paths.FAMILY_RECORD
    if not path.exists():
        return None
    found = json.read(path)["configurations"]
    # JSON escriu les claus com a text.
    return {int(seed): planned for seed, planned in found.items()}


def missing(folder):
    """Torna les seeds a les quals falta algun ajust.

    Cada una, amb les configuracions que no tenen el seu fitxer, o el tenen sense els
    seus segons al registre.
    """
    path = folder / paths.FAMILY_RECORD
    timed = json.read(path)["seconds"]
    found = {}
    for seed, planned in recorded(folder).items():
        absent = [
            one
            for one in planned
            # El fitxer es desa al procés de l'ajust, i els segons al pare quan torna:
            # un Ctrl+C entre tots dos deixava un ajust que no es tornava a fer.
            if not (folder / paths.MODEL.format(seed=seed, rank=one["rank"])).exists()
            or str(one["rank"]) not in timed.get(str(seed), {})
        ]
        if absent:
            found[seed] = absent
    return found


def complete(folder):
    """Diu si una família té pla per a cada seed i cap ajust que li falti.

    Un ajust falta com diu `missing`. Un registre sense `settings` és d'un altre codi, i
    no ho diu.
    """
    path = folder / paths.FAMILY_RECORD
    if not path.exists():
        return False
    found = json.read(path)
    if "settings" not in found:
        return False
    planned = {int(seed) for seed in found["configurations"]}
    return planned >= set(found["settings"]["SEEDS"]) and not missing(folder)
