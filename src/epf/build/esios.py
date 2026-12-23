"""The files downloaded of an ESIOS indicator, one a year: those a span misses or reads."""

import datetime
import pathlib

# Time after the last day that is read of a year, from which on its file is taken as
# complete.
_PUBLICATION_MARGIN = datetime.timedelta(days=2)


def _years(span):
    """Return the years that `span` touches, the first and the last day that are read."""
    return range(span[0].year, span[1].year + 1)


def _periods(span):
    """Yield, of each year of `span`, the name of the file, the first day and the last.

    It also yields the last day that is read of it, the year's or `span`'s. Each year is
    asked for whole.
    """
    for year in _years(span):
        last = datetime.date(year, 12, 31)
        yield str(year), datetime.date(year, 1, 1), last, min(last, span[1])


def _is_complete(path, last):
    """Say whether `path` was downloaded long enough after the last day that is read, `last`."""
    from epf.outside import zoneinfo

    if not path.exists():
        return False
    closed = (
        zoneinfo.market_midnight(last + datetime.timedelta(days=1))
        + _PUBLICATION_MARGIN
    )
    return zoneinfo.market_time(path.stat().st_mtime) >= closed


def missing(folder, span):
    """Return each year of `span` that `folder` does not have complete, without asking ESIOS anything.

    Of each one, the name of the file, the first day and the last. `span` is the first
    and the last day that are read.
    """
    return [
        (name, first, last)
        for name, first, last, read in _periods(span)
        if not _is_complete(pathlib.Path(folder) / f"{name}.json", read)
    ]


def files(folder, span):
    """Return the downloaded files of an indicator, one per year of `span`, in order.

    Only the `<year>.json`, and not the `.part` that an interrupted download may have
    left there. It refuses a folder that lacks some year of `span`.
    """
    from epf import Refusal
    from epf.shared.paths import relative

    found = {int(path.stem): path for path in pathlib.Path(folder).glob("????.json")}
    absent = [year for year in _years(span) if year not in found]
    # The missing year of an anchored indicator would be read as zeros of the anchor.
    if absent:
        where = f"{relative(folder)}/"
        said = (
            f"1 year missing in {where}, {absent[0]}"
            if len(absent) == 1
            else f"{len(absent)} years missing in {where}, the first {absent[0]}"
        )
        raise Refusal(f'{said}; download with "uv run epf download"')
    return [found[year] for year in _years(span)]
