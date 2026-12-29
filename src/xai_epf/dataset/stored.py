"""The dataset as it is kept: a table of a row an hour, and the record of its files."""

from pathlib import Path

import numpy as np
import pandas as pd

from xai_epf.files import paths, records
from xai_epf.system import System
from xai_epf.utils.fingerprint import fingerprint

_DATASET = paths.DATA / "dataset.csv"

# The digest of the dataset, and of each downloaded file it was made from.
_RECORD = paths.DATA / "dataset.json"

# The columns of each row's local day and hour.
_DAY, _HOUR = "day", "hour"


def content(found: dict[str, pd.DataFrame]) -> bytes:
    return _rows(found).to_csv(index=False, lineterminator="\n").encode()


def _rows(found: dict[str, pd.DataFrame]) -> pd.DataFrame:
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
    from xai_epf.inputs.days import instants, row_hours

    return instants(days).strftime("%Y-%m-%d"), row_hours(len(days))


def table(content: bytes) -> pd.DataFrame:
    from io import BytesIO

    # `round_trip`, the only pandas reader that returns exactly what was written: the
    # default one changes `0.1 + 0.2`.
    return pd.read_csv(
        BytesIO(content), float_precision="round_trip", encoding="utf-8"
    ).set_index([_DAY, _HOUR])


def save(system: System, content: bytes, read: dict[Path, str]) -> None:
    system.write(_DATASET, content)
    record = {
        "files": {
            path.relative_to(paths.DOWNLOADS).as_posix(): digest
            for path, digest in sorted(read.items())
        },
        "dataset": fingerprint([content]),
    }
    records.write(system, _RECORD, record)


def series(system: System) -> tuple[dict[str, pd.DataFrame], str]:
    from xai_epf.inputs.days import HOUR_COLUMNS

    content, digest = _current(system)
    rows = table(content)
    wide = rows.unstack(_HOUR)
    days = pd.DatetimeIndex(pd.to_datetime(wide.index, format="%Y-%m-%d"), name=_DAY)
    found = {}
    for name in rows.columns:
        frame = pd.DataFrame(wide[name].to_numpy(), index=days, columns=HOUR_COLUMNS)
        # An empty day outside a series' stretch would make a row with the price to
        # predict absent.
        present = frame.index[frame.notna().any(axis="columns")]
        found[name] = frame.loc[present[0] : present[-1]]
    return found, digest


def _current(system: System) -> tuple[bytes, str]:
    """Refuse one whose files changed, as a download does those of incomplete years."""
    from xai_epf import Refusal
    from xai_epf.dataset.esios import files
    from xai_epf.files import unreadable
    from xai_epf.terminal.commands import DATASET, typed
    from xai_epf.utils.wording import with_first

    again = f'recreate with "{typed(DATASET)}"'
    if not (system.is_file(_DATASET) and system.is_file(_RECORD)):
        raise Refusal(
            f"no dataset in {paths.relative(paths.DATA)}/; create with "
            f'"{typed(DATASET)}"'
        )
    record = records.read(system, _RECORD, {"files": dict, "dataset": str}, again)
    changed = [
        name
        for name, digest in record["files"].items()
        if not system.is_file(paths.DOWNLOADS / name)
        or fingerprint([files.content(system, paths.DOWNLOADS / name)]) != digest
    ]
    if changed:
        found = with_first(
            len(changed),
            "of the downloaded files it read has changed or is not there",
            "of the downloaded files it read have changed or are not there",
            paths.relative(paths.DOWNLOADS / changed[0]),
        )
        raise Refusal(f"the dataset is stale: {found}; {again}")
    with unreadable.refused(_DATASET, again), system.open(_DATASET, "rb") as file:
        content = file.read()
    digest = fingerprint([content])
    if digest != record["dataset"]:
        raise Refusal(
            f"{paths.relative(_DATASET)} has changed since it was made; {again}"
        )
    return content, digest
