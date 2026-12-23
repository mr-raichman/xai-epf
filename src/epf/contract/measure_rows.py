"""How the rows of a measure are found among a pass's numbers, by family and keys."""


def rows(frame, measure, family, **keys):
    """Torna les files d'una mesura i una família dels números d'una passada, `frame`.

    Una clau de `keys` amb un valor hi ha de tenir aquest valor, i una amb `None`, ser
    buida; `family` també. Una clau que no hi és pot valer qualsevol cosa.
    """
    found = frame[frame["measure"] == measure]
    for key, value in {"family": family, **keys}.items():
        found = found[found[key].isna() if value is None else found[key] == value]
    return found
