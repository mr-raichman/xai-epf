"""The prediction a saved model explains, at the rows of its explained days."""


def explained_prediction(found, per_day):
    """Return the prediction a file, `found`, explains, at its explained rows.

    It is the family's: the saved one, in price, minus the reference of each row if the
    file carries one. `per_day` are the rows of each day, as in `_explained_rows`.
    """
    rows = _explained_rows(found, per_day)
    if "reference" not in found:
        return found["predicted"][rows]
    return found["predicted"][rows] - found["reference"][rows]


def _explained_rows(found, per_day):
    """Return the test rows of a file, `found`, that are of the explained days.

    They are the first ones, `per_day` per day, because the partition gives the days of
    each part in date order and the first test days are explained. It fails if the
    explained days of the file are not the first of its test days.
    """
    import numpy as np

    explained, test = found["days_explained"], found["days_test"]
    if not np.array_equal(explained, test[: len(explained)]):
        raise ValueError(
            "els dies explicats del fitxer no són els primers dels seus dies de prova"
        )
    return slice(0, per_day * len(explained))
