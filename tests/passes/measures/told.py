"""How a value is found among the rows of measures a test was given."""

from xai_epf.passes.measures.table import Row


def values(rows: list[Row], measure: str, **keys: str | float | None) -> list[float]:
    """Return the values of the rows of a measure that say each of `keys`.

    A row that does not say a key says None of it.
    """
    return [
        float(value)
        for row in rows
        if row["measure"] == measure
        and all(row.get(key) == said for key, said in keys.items())
        for value in [row["value"]]
        if value is not None and not isinstance(value, str)
    ]


def value(rows: list[Row], measure: str, **keys: str | float | None) -> float:
    """Return the value of the only row there is, and fail where it is not one."""
    (found,) = values(rows, measure, **keys)
    return found
