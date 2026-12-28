"""An indicator's downloaded files, one a year: those a span misses, those it reads."""

import datetime as dt
from contextlib import AbstractContextManager
from pathlib import Path

from xai_epf.commands import DATASET, DOWNLOAD, typed
from xai_epf.dataset.esios.answer import Published
from xai_epf.door import Door

# Time after the last day that is read of a year, from which on its file is taken as
# complete.
_PUBLICATION_MARGIN = dt.timedelta(days=2)

# What a person does about a file that is not there, or that cannot be read once
# deleted: one that is there is not downloaded again.
_MEND = f'download with "{typed(DATASET, DOWNLOAD)}"'


def files(folder: Path, span: tuple[dt.date, dt.date]) -> dict[int, Path]:
    """Return the file of each year that `span` touches, there or not."""
    return {
        year: folder / f"{year}.json" for year in range(span[0].year, span[1].year + 1)
    }


def missing(
    door: Door, folder: Path, span: tuple[dt.date, dt.date]
) -> list[tuple[dt.date, dt.date, Path]]:
    """Return each year that `folder` does not hold complete, of the days of `span`.

    Of each one, the first day and the last, which are the year's and not `span`'s, and
    the file they go to.
    """
    whole = [
        (dt.date(year, 1, 1), dt.date(year, 12, 31), path)
        for year, path in files(folder, span).items()
    ]
    return [
        (first, last, path)
        for first, last, path in whole
        if not _is_complete(door, path, min(last, span[1]))
    ]


def refuse_absent(door: Door, folder: Path, found: dict[int, Path]) -> None:
    """Refuse the folder of an indicator that lacks the file of some year of `found`.

    That of an anchored indicator would be read as zeros of the anchor.
    """
    from xai_epf import Refusal
    from xai_epf.paths import relative
    from xai_epf.wording import with_first

    absent = [year for year, path in found.items() if not door.exists(path)]
    if absent:
        where = f"{relative(folder)}/"
        said = with_first(
            len(absent),
            f"year missing in {where}",
            f"years missing in {where}",
            absent[0],
        )
        raise Refusal(f"{said}; {_MEND}")


def content(door: Door, path: Path) -> bytes:
    """Return what a downloaded file holds, refused where it cannot be read."""
    with _refused(path), door.open(path, "rb") as file:
        return file.read()


def values(path: Path, content: bytes) -> list[Published]:
    """Return the values in the content of a downloaded file, refused with none."""
    from xai_epf.dataset.esios.answer import published

    with _refused(path):
        return published(content)


def _refused(path: Path) -> AbstractContextManager[None]:
    from xai_epf import unreadable

    return unreadable.refused(path, f"delete it and {_MEND}")


def _is_complete(door: Door, path: Path, last: dt.date) -> bool:
    """Say whether `path` was downloaded long enough after `last`, its last day read."""
    from xai_epf.dataset.esios import clock

    if not door.exists(path):
        return False
    closed = clock.midnight(last + dt.timedelta(days=1)) + _PUBLICATION_MARGIN
    return clock.local(door.modified(path)) >= closed
