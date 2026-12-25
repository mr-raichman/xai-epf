"""An ESIOS indicator's downloaded files, one a year: those a span misses or reads."""

import datetime as dt
from collections.abc import Iterator
from pathlib import Path

from xai_epf.door import Door

# Time after the last day that is read of a year, from which on its file is taken as
# complete.
_PUBLICATION_MARGIN = dt.timedelta(days=2)


def _years(span: tuple[dt.date, dt.date]) -> range:
    """Return the years `span` touches, the first and the last day that are read."""
    return range(span[0].year, span[1].year + 1)


def _periods(
    span: tuple[dt.date, dt.date],
) -> Iterator[tuple[str, dt.date, dt.date, dt.date]]:
    """Yield, of each year of `span`, the name of the file, the first day and the last.

    It also yields the last day that is read of it, the year's or `span`'s. Each year is
    asked for whole.
    """
    for year in _years(span):
        last = dt.date(year, 12, 31)
        yield str(year), dt.date(year, 1, 1), last, min(last, span[1])


def _is_complete(door: Door, path: Path, last: dt.date) -> bool:
    """Say whether `path` was downloaded long enough after `last`, its last day read."""
    from xai_epf.outside import zoneinfo

    if not door.exists(path):
        return False
    closed = zoneinfo.market_midnight(last + dt.timedelta(days=1)) + _PUBLICATION_MARGIN
    return zoneinfo.market_time(door.modified(path)) >= closed


def missing(
    door: Door, folder: Path, span: tuple[dt.date, dt.date]
) -> list[tuple[str, dt.date, dt.date]]:
    """Return each year of `span` that `folder` does not hold complete.

    Of each one, the name of the file, the first day and the last. `span` is the first
    and the last day that are read. It asks ESIOS nothing.
    """
    return [
        (name, first, last)
        for name, first, last, read in _periods(span)
        if not _is_complete(door, folder / f"{name}.json", read)
    ]


def files(door: Door, folder: Path, span: tuple[dt.date, dt.date]) -> list[Path]:
    """Return the downloaded files of an indicator, one per year of `span`, in order.

    Only the `<year>.json`, and not the `.part` that an interrupted download may have
    left there. It refuses a folder that lacks some year of `span`.
    """
    from xai_epf import Refusal
    from xai_epf.shared.counted import with_first
    from xai_epf.shared.paths import relative

    found = {int(path.stem): path for path in door.glob(folder, "????.json")}
    absent = [year for year in _years(span) if year not in found]
    # The missing year of an anchored indicator would be read as zeros of the anchor.
    if absent:
        where = f"{relative(folder)}/"
        said = with_first(
            len(absent),
            f"year missing in {where}",
            f"years missing in {where}",
            absent[0],
        )
        raise Refusal(f'{said}; download with "uv run xai-epf download"')
    return [found[year] for year in _years(span)]
