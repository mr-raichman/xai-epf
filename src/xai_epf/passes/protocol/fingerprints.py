"""What a pass is told apart by: its code, its dataset, its matrices, its libraries."""

import datetime as dt
from collections.abc import Collection, Iterable, Iterator, Mapping
from pathlib import Path

import pandas as pd

from xai_epf import paths
from xai_epf.door import Door
from xai_epf.fingerprint import fingerprint
from xai_epf.records import encoded

# How each fingerprint that is not the present one is told. The dataset's is kept and
# not compared: a new dataset with a series of another information set does not change
# the matrices of this one.
_DIFFERENT = {
    "code": "different code",
    "matrices": "other matrices",
    "environment": "other libraries",
}


def fingerprints(
    door: Door,
    tables: Iterable[pd.DataFrame | pd.Series | None],
    deleted: dict[dt.date, str | list[str]],
    dataset: str,
) -> dict[str, str]:
    """Return each fingerprint by its name, the `dataset`'s as it comes.

    That of the matrices is of their `tables` and of their `deleted` days.
    """
    return {
        "code": _code(door),
        "dataset": dataset,
        "matrices": fingerprint(_matrices_bytes(tables, deleted)),
        "environment": fingerprint([_content(door, paths.LOCK)]),
    }


def told_apart(
    started: Collection[Mapping[str, str | None]],
    now: Mapping[str, str],
    but: Collection[str],
) -> str | None:
    """Return how a pass was begun, where that is not as it would be `now`.

    `started` are the fingerprints it was begun with, or each of its families was, and
    `but` the names of those that do not count.
    """
    then = [
        other
        for name, other in _DIFFERENT.items()
        if name not in but and any(one[name] != now[name] for one in started)
    ]
    return f"was begun with {' and '.join(then)}" if then else None


def _code(door: Door) -> str:
    """Return the fingerprint of the package, of all its `.py` files.

    Each file enters it in the order of its path inside the package, written with `/`,
    and with this path before it, so that the same copy gives the same one on Windows
    and on Linux; any change, in a comment too, changes it.
    """
    found = {
        path.relative_to(paths.PACKAGE).as_posix(): path
        for path in door.glob(paths.PACKAGE, "**/*.py")
    }
    return fingerprint(
        chunk
        for name in sorted(found)
        for chunk in (name.encode() + b"\n", _content(door, found[name]) + b"\n")
    )


def _content(door: Door, path: Path) -> bytes:
    """Return what a text file holds, its Windows line endings as Linux ones."""
    with door.open(path, "rb") as file:
        return file.read().replace(b"\r\n", b"\n")


def _matrices_bytes(
    tables: Iterable[pd.DataFrame | pd.Series | None],
    deleted: dict[dt.date, str | list[str]],
) -> Iterator[bytes]:
    from xai_epf.records import plain

    for table in tables:
        yield from _table_bytes(table)
    yield encoded(plain(deleted))


def _table_bytes(table: pd.DataFrame | pd.Series | None) -> list[bytes]:
    """Return the bytes of a table: its columns, its days and its values."""
    import numpy as np

    if table is None:
        return [b"None"]
    names = table.columns if isinstance(table, pd.DataFrame) else [table.name]
    return [
        encoded([str(name) for name in names]),
        table.index.to_numpy().astype(np.int64).tobytes(),
        table.to_numpy(dtype=np.float64).tobytes(),
    ]
