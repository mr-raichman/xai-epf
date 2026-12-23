"""The prediction a saved model explains, at the rows of its explained days."""


def explained_prediction(found, per_day):
    """Torna la predicció que explica un fitxer, `found`, a les seves files explicades.

    És la de la família: la desada, en preu, menys la referència de cada fila si el
    fitxer en porta. `per_day` són les files de cada dia, com a `_explained_rows`.
    """
    rows = _explained_rows(found, per_day)
    if "reference" not in found:
        return found["predicted"][rows]
    return found["predicted"][rows] - found["reference"][rows]


def _explained_rows(found, per_day):
    """Torna les files de prova d'un fitxer, `found`, que són dels dies explicats.

    Són les primeres, `per_day` per dia, perquè la partició dona els dies de cada part
    en ordre de data i s'expliquen els primers dies de prova. Falla si els dies
    explicats del fitxer no són els primers dels seus dies de prova.
    """
    import numpy as np

    explained, test = found["days_explained"], found["days_test"]
    if not np.array_equal(explained, test[: len(explained)]):
        raise ValueError(
            "els dies explicats del fitxer no són els primers dels seus dies de prova"
        )
    return slice(0, per_day * len(explained))
