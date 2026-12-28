"""The dataset as it is kept: a table of a row an hour, and the record of its files."""

from pathlib import Path

import numpy as np
import pandas as pd

from xai_epf import paths, records
from xai_epf.door import Door
from xai_epf.fingerprint import fingerprint

_DATASET = paths.DATA / "dataset.csv"

# The digest of the dataset, and of each downloaded file it was made from.
_RECORD = paths.DATA / "dataset.json"

# The two columns that say which local day and which hour each row is.
_DAY, _HOUR = "day", "hour"


def content(found: dict[str, pd.DataFrame]) -> bytes:
    """Return the dataset's file, of each series of `found` in days by hours."""
    return _rows(found).to_csv(index=False, lineterminator="\n").encode()


def _rows(found: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return a row per local day and hour, with a column per series.

    It goes from the first day that some series has to the last, and each column is
    empty outside the stretch of its series.
    """
    days = pd.date_range(
        min(frame.index[0] for frame in found.values()),
        max(frame.index[-1] for frame in found.values()),
        freq="D",
    )
    day, hour = written_hours(days)
    rows = pd.DataFrame({_DAY: day, _HOUR: hour})
    for name, frame in found.items():
        rows[name] = frame.reindex(days).to_numpy().ravel()
    return rows


def written_hours(days: pd.Index) -> tuple[pd.Index, np.ndarray]:
    """Return the day, `YYYY-MM-DD`, and the hour of each hour of `days`."""
    from xai_epf.days import instants, row_hours

    return instants(days).strftime("%Y-%m-%d"), row_hours(len(days))


def table(content: bytes) -> pd.DataFrame:
    """Return what the dataset's file holds, a column per series.

    The index is the day, as text, and the hour, from 0 to 23.
    """
    from io import BytesIO

    # `round_trip`, the only pandas reader that returns exactly what was written: the
    # default one changes `0.1 + 0.2`.
    return pd.read_csv(
        BytesIO(content), float_precision="round_trip", encoding="utf-8"
    ).set_index([_DAY, _HOUR])


def save(door: Door, content: bytes, read: dict[Path, str]) -> None:
    """Write the dataset's file and its record.

    `read` is the digest of each downloaded file it was made from.
    """
    door.write(_DATASET, content)
    record = {
        "files": {
            path.relative_to(paths.DOWNLOADS).as_posix(): digest
            for path, digest in sorted(read.items())
        },
        "dataset": fingerprint([content]),
    }
    records.write(door, _RECORD, record)


def series(door: Door) -> tuple[dict[str, pd.DataFrame], str]:
    """Read each series, by its name, in days by hours, and the dataset's digest.

    Each one goes from the first to the last day with any value: an empty day outside
    the stretch of a series would make a row with the price to predict absent.
    """
    from xai_epf.days import HOUR_COLUMNS

    content, digest = _current(door)
    rows = table(content)
    wide = rows.unstack(_HOUR)
    days = pd.DatetimeIndex(pd.to_datetime(wide.index, format="%Y-%m-%d"), name=_DAY)
    found = {}
    for name in rows.columns:
        frame = pd.DataFrame(wide[name].to_numpy(), index=days, columns=HOUR_COLUMNS)
        present = frame.index[frame.notna().any(axis="columns")]
        found[name] = frame.loc[present[0] : present[-1]]
    return found, digest


def _current(door: Door) -> tuple[bytes, str]:
    """Return what the dataset's file holds and its digest, if it is not stale.

    It refuses one that is not there or that is stale: the files it was made from must
    be as they were, and its own as it was written. A download writes again the file of
    each year that is not complete yet, so that one with no dataset made after it is
    refused too.
    """
    from xai_epf import Refusal, unreadable
    from xai_epf.commands import DATASET, typed
    from xai_epf.dataset.esios import files
    from xai_epf.wording import with_first

    again = f'recreate with "{typed(DATASET)}"'
    if not (door.is_file(_DATASET) and door.is_file(_RECORD)):
        raise Refusal(
            f"no dataset in {paths.relative(paths.DATA)}/; create with "
            f'"{typed(DATASET)}"'
        )
    record = records.read(door, _RECORD, {"files": dict, "dataset": str}, again)
    changed = [
        name
        for name, digest in record["files"].items()
        if not door.is_file(paths.DOWNLOADS / name)
        or fingerprint([files.content(door, paths.DOWNLOADS / name)]) != digest
    ]
    if changed:
        found = with_first(
            len(changed),
            "of the downloaded files it read has changed or is not there",
            "of the downloaded files it read have changed or are not there",
            paths.relative(paths.DOWNLOADS / changed[0]),
        )
        raise Refusal(f"the dataset is stale: {found}; {again}")
    with unreadable.refused(_DATASET, again), door.open(_DATASET, "rb") as file:
        content = file.read()
    digest = fingerprint([content])
    if digest != record["dataset"]:
        raise Refusal(
            f"{paths.relative(_DATASET)} has changed since it was made; {again}"
        )
    return content, digest
