"""Les famílies, pels noms que pren `--family`, i quan una passada és acabada."""

import json

from epf import Refusal, paths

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


def named(names):
    """Torna les famílies que diu `names`, en ordre.

    Totes si `names` és `None`, i cap si cap no hi és. Un model diu totes les seves
    famílies, i on un model i una família es diuen igual, el nom és el del model:
    `lightgbm` vol dir l'arbre i la seva sonda de datació. Refusa un nom que no és cap
    família ni cap model.
    """
    if names is None:
        return list(EVERY)
    unknown = [name for name in names if name not in MODELS and name not in EVERY]
    if unknown:
        quoted = ", ".join(f'"{name}"' for name in unknown)
        verb = "és" if len(unknown) == 1 else "són"
        raise Refusal(
            f"{quoted} no {verb} cap família ni cap model; les famílies: "
            f"{', '.join(EVERY)}; els models: {', '.join(MODELS)}"
        )
    wanted = {family for name in names for family in MODELS.get(name, (name,))}
    return [family for family in EVERY if family in wanted]


def recorded(folder):
    """Torna el pla del registre d'una família, o `None` si encara no en té.

    El pla són les configuracions de cada seed.
    """
    path = folder / paths.FAMILY_RECORD
    if not path.exists():
        return None
    found = json.loads(path.read_text(encoding="utf-8"))["configurations"]
    # JSON escriu les claus com a text.
    return {int(seed): planned for seed, planned in found.items()}


def missing(folder):
    """Torna les seeds a les quals falta algun ajust.

    Cada una, amb les configuracions que no tenen el seu fitxer, o el tenen sense els
    seus segons al registre.
    """
    path = folder / paths.FAMILY_RECORD
    timed = json.loads(path.read_text(encoding="utf-8"))["seconds"]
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
    found = json.loads(path.read_text(encoding="utf-8"))
    if "settings" not in found:
        return False
    planned = {int(seed) for seed in found["configurations"]}
    return planned >= set(found["settings"]["SEEDS"]) and not missing(folder)
