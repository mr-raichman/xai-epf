"""What a pass is told apart by: its code, its dataset, its matrices, its libraries."""

import datetime as dt
from collections.abc import Collection, Iterable, Iterator, Mapping
from pathlib import Path

import pandas as pd

from xai_epf.files import paths
from xai_epf.files.records import encoded
from xai_epf.system import System
from xai_epf.utils.fingerprint import fingerprint

# The dataset's is kept and not compared: a new dataset with a series of another
# information set does not change the matrices of this one.
_DIFFERENT = {
    "code": "different code",
    "matrices": "other matrices",
    "environment": "other libraries",
}


def fingerprints(
    system: System,
    tables: Iterable[pd.DataFrame | pd.Series | None],
    deleted: dict[dt.date, str | list[str]],
    dataset: str,
) -> dict[str, str]:
    return {
        "code": _code(system),
        "dataset": dataset,
        "matrices": fingerprint(_matrices_bytes(tables, deleted)),
        "environment": fingerprint([_content(system, paths.LOCK)]),
    }


def told_apart(
    started: Collection[Mapping[str, str | None]],
    now: Mapping[str, str],
    but: Collection[str],
) -> str | None:
    then = [
        other
        for name, other in _DIFFERENT.items()
        if name not in but and any(one[name] != now[name] for one in started)
    ]
    return f"was begun with {' and '.join(then)}" if then else None


def _code(system: System) -> str:
    """Give the same copy the same one on Windows and on Linux.

    Any change gives another, one in a comment too.
    """
    found = {
        path.relative_to(paths.PACKAGE).as_posix(): path
        for path in system.glob(paths.PACKAGE, "**/*.py")
    }
    return fingerprint(
        chunk
        for name in sorted(found)
        for chunk in (name.encode() + b"\n", _content(system, found[name]) + b"\n")
    )


def _content(system: System, path: Path) -> bytes:
    with system.open(path, "rb") as file:
        return file.read().replace(b"\r\n", b"\n")


def _matrices_bytes(
    tables: Iterable[pd.DataFrame | pd.Series | None],
    deleted: dict[dt.date, str | list[str]],
) -> Iterator[bytes]:
    from xai_epf.files.records import plain

    for table in tables:
        yield from _table_bytes(table)
    yield encoded(plain(deleted))


def _table_bytes(table: pd.DataFrame | pd.Series | None) -> list[bytes]:
    import numpy as np

    if table is None:
        return [b"None"]
    names = table.columns if isinstance(table, pd.DataFrame) else [table.name]
    return [
        encoded([str(name) for name in names]),
        table.index.to_numpy().astype(np.int64).tobytes(),
        table.to_numpy(dtype=np.float64).tobytes(),
    ]
