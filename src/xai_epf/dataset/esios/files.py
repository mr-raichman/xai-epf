"""An indicator's downloaded files, one a year: those a span misses, those it reads."""

import datetime as dt
from contextlib import AbstractContextManager
from pathlib import Path

from xai_epf.dataset.esios.answer import Published
from xai_epf.system import System
from xai_epf.terminal.commands import DATASET, DOWNLOAD, typed

# The time after a year's last day read from which on its file is taken as complete.
_PUBLICATION_MARGIN = dt.timedelta(days=2)

# What a person does about a file that is not there, or, once deleted, about one that
# cannot be read: a complete one that is there is not downloaded again.
_MEND = f'download with "{typed(DATASET, DOWNLOAD)}"'


def files(folder: Path, span: tuple[dt.date, dt.date]) -> dict[int, Path]:
    return {
        year: folder / f"{year}.json" for year in range(span[0].year, span[1].year + 1)
    }


def missing(
    system: System, folder: Path, span: tuple[dt.date, dt.date]
) -> list[tuple[dt.date, dt.date, Path]]:
    """Give each year whole, from its first day to its last, beyond `span` too."""
    whole = [
        (dt.date(year, 1, 1), dt.date(year, 12, 31), path)
        for year, path in files(folder, span).items()
    ]
    return [
        (first, last, path)
        for first, last, path in whole
        if not _is_complete(system, path, min(last, span[1]))
    ]


def refuse_absent(system: System, folder: Path, found: dict[int, Path]) -> None:
    """Stop an absent year of an anchored indicator from being read as zeros."""
    from xai_epf import Refusal
    from xai_epf.files.paths import relative
    from xai_epf.utils.wording import with_first

    absent = [year for year, path in found.items() if not system.exists(path)]
    if absent:
        where = f"{relative(folder)}/"
        said = with_first(
            len(absent),
            f"year missing in {where}",
            f"years missing in {where}",
            absent[0],
        )
        raise Refusal(f"{said}; {_MEND}")


def content(system: System, path: Path) -> bytes:
    with _refused(path), system.open(path, "rb") as file:
        return file.read()


def values(path: Path, content: bytes) -> list[Published]:
    from xai_epf.dataset.esios.answer import published

    with _refused(path):
        return published(content)


def _refused(path: Path) -> AbstractContextManager[None]:
    from xai_epf.files import unreadable

    return unreadable.refused(path, f"delete it and {_MEND}")


def _is_complete(system: System, path: Path, last: dt.date) -> bool:
    from xai_epf.dataset.esios import clock

    if not system.exists(path):
        return False
    closed = clock.midnight(last + dt.timedelta(days=1)) + _PUBLICATION_MARGIN
    return clock.local(system.modified(path)) >= closed
