"""How a measure is found among a pass's numbers, by family and keys."""


def rows(frame, measure, family, **keys):
    """Return the rows of a measure and a family from the numbers of a pass, `frame`.

    A key of `keys` with a value must have that value there, and one with `None`, be
    empty; `family` too. A key that is not there can be anything. The values of the
    rows, some of them counts there, come as decimal numbers.
    """
    found = frame[frame["measure"] == measure]
    for key, value in {"family": family, **keys}.items():
        found = found[found[key].isna() if value is None else found[key] == value]
    return found.astype({"value": float})


def number(frame, measure, family, **keys):
    """Return the value of the only row `rows` finds, and fail if it is not one."""
    return rows(frame, measure, family, **keys)["value"].item()


def having(frame, measure, named, **keys):
    """Return the families of `named` with some row of a measure, as `rows` finds it."""
    return [
        family for family in named if not rows(frame, measure, family, **keys).empty
    ]
