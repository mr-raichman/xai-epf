"""The fingerprint of the matrices: the SHA-256 of all that is read of them."""

import datetime as dt
from collections.abc import Iterable, Iterator

import pandas as pd

from xai_epf.outside import json


def fingerprint(
    tables: Iterable[pd.DataFrame | pd.Series | None],
    deleted: dict[dt.date, str | list[str]],
) -> str:
    """Return the fingerprint of some matrices, the SHA-256 of all read of them.

    Of each of their `tables`, the columns, the days and the values in `float64`; and
    the `deleted` days with their reason.
    """
    from xai_epf.outside import hashlib

    return hashlib.hexdigest(_fingerprinted(tables, deleted))


def _fingerprinted(
    tables: Iterable[pd.DataFrame | pd.Series | None],
    deleted: dict[dt.date, str | list[str]],
) -> Iterator[bytes]:
    """Return one by one the bytes of the matrices entering the fingerprint."""
    from xai_epf.shared import writable

    for part in tables:
        yield from _written(part)
    yield json.encoded(writable.plain(deleted))


def _written(part: pd.DataFrame | pd.Series | None) -> list[bytes]:
    """Return the bytes of a table, `part`: its columns, its days and its values."""
    import numpy as np

    if part is None:
        return [b"None"]
    names = part.columns if isinstance(part, pd.DataFrame) else [part.name]
    return [
        json.encoded([str(name) for name in names]),
        part.index.to_numpy().astype(np.int64).tobytes(),
        part.to_numpy(dtype=np.float64).tobytes(),
    ]
