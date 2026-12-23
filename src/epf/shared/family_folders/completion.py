"""How far a family of a pass got, as its record and its files say it.

Its plan, the fits it misses and whether it is complete.
"""

from epf.shared.family_folders import family_files
from epf.outside import json


def recorded(folder):
    """Torna el pla del registre d'una família, o `None` si encara no en té.

    El pla són les configuracions de cada seed.
    """
    path = folder / family_files.FAMILY_RECORD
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
    path = folder / family_files.FAMILY_RECORD
    timed = json.read(path)["seconds"]
    found = {}
    for seed, planned in recorded(folder).items():
        absent = [
            one
            for one in planned
            # El fitxer es desa al procés de l'ajust, i els segons al pare quan torna:
            # un Ctrl+C entre tots dos deixava un ajust que no es tornava a fer.
            if not (
                folder / family_files.MODEL.format(seed=seed, rank=one["rank"])
            ).exists()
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
    path = folder / family_files.FAMILY_RECORD
    if not path.exists():
        return False
    found = json.read(path)
    if "settings" not in found:
        return False
    planned = {int(seed) for seed in found["configurations"]}
    return planned >= set(found["settings"]["SEEDS"]) and not missing(folder)
