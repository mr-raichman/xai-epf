"""The fingerprint of the matrices: the SHA-256 of all that is read of them."""

from epf.outside import json


def fingerprint(built):
    """Return some matrices' fingerprint, `built`, the SHA-256 of all read of them.

    Of each table, the columns, the days and the values in `float64`: the two matrices,
    the price of their rows, the price series and the reference; and the deleted days
    with their reason.
    """
    from epf.outside import hashlib

    return hashlib.hexdigest(_fingerprinted(built))


def _fingerprinted(built):
    """Return one by one the bytes of the matrices `built` entering the fingerprint."""
    from epf.shared import writable

    (X, y), (rows, target) = built.daily, built.hourly
    for part in (X, y, rows, target, built.actual, built.price, built.reference):
        yield from _written(part)
    yield json.encoded(writable.plain(built.deleted))


def _written(part):
    """Return the bytes of a table, `part`: its columns, its days and its values."""
    import numpy as np
    import pandas as pd

    if part is None:
        return [b"None"]
    names = part.columns if isinstance(part, pd.DataFrame) else [part.name]
    return [
        json.encoded([str(name) for name in names]),
        part.index.asi8.tobytes(),
        part.to_numpy(dtype=np.float64).tobytes(),
    ]
