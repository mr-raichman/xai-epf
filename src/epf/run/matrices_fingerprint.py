"""The fingerprint of the matrices: the SHA-256 of all that is read of them."""


def fingerprint(built):
    """Torna l'empremta d'unes matrius, `built`, la SHA-256 de tot el que en llegeixen.

    De cada taula, les columnes, els dies i els valors en `float64`: les dues matrius,
    el preu de les seves files, la sèrie del preu i la referència; i els dies suprimits
    amb el seu motiu.
    """
    from epf.outside import hashlib

    return hashlib.hexdigest(_fingerprinted(built))


def _fingerprinted(built):
    """Torna, un a un, els bytes de les matrius `built` que n'entren a l'empremta."""
    import numpy as np
    import pandas as pd

    from epf.contract import writable
    from epf.outside import json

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
