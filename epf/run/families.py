"""Les famílies, pels noms que pren `--family`, i quan una passada és acabada."""

import json

from epf import Refusal, paths

# Cada família, en l'ordre en què es fan, es mostren i s'escriuen a tot arreu, amb el
# model que la té i els mòduls del model que l'ajusten, la cerquen i la dibuixen, o
# `None` si no en té cap, que s'importen quan es fan servir.
MODULES = {
    "dnn": {
        "model": "dnn",
        "train": "epf.models.dnn.train",
        "search": "epf.models.dnn.search",
        "figures": "epf.models.dnn.figures",
    },
    "elastic_net": {
        "model": "elastic_net",
        "train": "epf.models.elastic_net.train",
        "search": "epf.models.elastic_net.search",
        "figures": "epf.models.elastic_net.figures",
    },
    "lightgbm": {
        "model": "lightgbm",
        "train": "epf.models.lightgbm.train",
        "search": "epf.models.lightgbm.search",
        "figures": "epf.models.lightgbm.figures",
    },
    "date_probe": {
        "model": "lightgbm",
        "train": "epf.models.lightgbm.date_probe",
        "search": None,
        "figures": None,
    },
    "floor": {
        "model": "floor",
        "train": "epf.models.floor.train",
        "search": None,
        "figures": None,
    },
    "naive_similar_day": {
        "model": "naive",
        "train": "epf.models.naive.train",
        "search": None,
        "figures": None,
    },
    "naive_previous_week": {
        "model": "naive",
        "train": "epf.models.naive.train",
        "search": None,
        "figures": None,
    },
    "naive_previous_day": {
        "model": "naive",
        "train": "epf.models.naive.train",
        "search": None,
        "figures": None,
    },
}

EVERY = tuple(MODULES)

# Les famílies de cada model, en ordre.
MODELS = {
    model: tuple(family for family in EVERY if MODULES[family]["model"] == model)
    for model in dict.fromkeys(found["model"] for found in MODULES.values())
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
