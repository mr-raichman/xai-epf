"""The fingerprint of the matrices: the SHA-256 of all that is read of them."""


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
    import numpy as np
    import pandas as pd

    from epf.outside import json
    from epf.shared import writable

    (X, y), (rows, target) = built.daily, built.hourly
    for part in (X, y, rows, target, built.actual, built.price, built.reference):
        if part is None:
            yield b"None"
            continue
        names = part.columns if isinstance(part, pd.DataFrame) else [part.name]
        yield json.encoded([str(name) for name in names])
        yield part.index.asi8.tobytes()
        yield part.to_numpy(dtype=np.float64).tobytes()
    yield json.encoded(writable.plain(built.deleted))
