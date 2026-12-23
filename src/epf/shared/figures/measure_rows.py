"""How the rows of a measure are found among a pass's numbers, by family and keys."""


def rows(frame, measure, family, **keys):
    """Return the rows of a measure and a family from the numbers of a pass, `frame`.

    A key of `keys` with a value must have that value there, and one with `None`, be
    empty; `family` too. A key that is not there can be anything.
    """
    found = frame[frame["measure"] == measure]
    for key, value in {"family": family, **keys}.items():
        found = found[found[key].isna() if value is None else found[key] == value]
    return found
