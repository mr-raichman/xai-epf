"""The files whose rows a `day` column names: the dataset read, the matrices written."""

from pathlib import Path

import pandas as pd

from xai_epf.door import Door

_DAY = "day"

# Each matrix the models of a pass read, the daily one and the hourly one, at the top of
# the pass.
_MATRIX = "matrix_{name}.csv"


def _current(door: Door) -> tuple[bytes, str]:
    """Return what `dataset.csv` holds and its digest, if it is of the current files.

    It refuses one that is not there or that is not: the files it read must be as they
    were, and `dataset.csv` as it was written. A download writes again the file of each
    year that is not complete yet, so that a download not followed by `xai-epf dataset`
    is refused too.
    """
    from xai_epf import Refusal
    from xai_epf.outside import hashlib, json
    from xai_epf.shared import paths
    from xai_epf.shared.counted import with_first

    again = 'recreate with "uv run xai-epf dataset"'
    if not (door.is_file(paths.DATASET) and door.is_file(paths.DATASET_RECORD)):
        raise Refusal(
            f"no dataset in {paths.relative(paths.DATA)}/; create with "
            f'"uv run xai-epf dataset"'
        )
    record = json.read(door, paths.DATASET_RECORD)
    changed = [
        name
        for name, digest in record["files"].items()
        if not door.is_file(paths.DOWNLOADS / name)
        or hashlib.hexdigest([door.read_once(paths.DOWNLOADS / name)]) != digest
    ]
    if changed:
        files = with_first(
            len(changed),
            "of the downloaded files it read has changed or is not there",
            "of the downloaded files it read have changed or are not there",
            paths.relative(paths.DOWNLOADS / changed[0]),
        )
        raise Refusal(f"the dataset is stale: {files}; {again}")
    content = door.read_once(paths.DATASET)
    digest = hashlib.hexdigest([content])
    if digest != record["dataset"]:
        raise Refusal(
            f"{paths.relative(paths.DATASET)} has changed since it was made; {again}"
        )
    return content, digest


def series(door: Door) -> tuple[dict[str, pd.DataFrame], str]:
    """Read each series of the dataset, by its name, in days by hours.

    Each one goes from the first to the last day with any value: an empty day outside
    the stretch of a series would make a row with the price to predict absent. It also
    returns the digest of the dataset, and refuses one that is not there or that is
    stale.
    """
    from xai_epf.door import tabled
    from xai_epf.shared.calendar.calendar_columns import HOUR
    from xai_epf.shared.calendar.hour_columns import HOUR_COLUMNS

    content, digest = _current(door)
    table = tabled(content)
    wide = table.pivot(index=_DAY, columns=HOUR)
    days = pd.DatetimeIndex(pd.to_datetime(wide.index, format="%Y-%m-%d"), name=_DAY)
    found = {}
    for name in table.columns.drop([_DAY, HOUR]):
        frame = pd.DataFrame(wide[name].to_numpy(), index=days, columns=HOUR_COLUMNS)
        present = frame.index[frame.notna().any(axis="columns")]
        found[name] = frame.loc[present[0] : present[-1]]
    return found, digest


def write(
    door: Door,
    X: pd.DataFrame,
    rows: pd.DataFrame,
    actual: pd.DataFrame,
    reference: pd.Series | None,
    folder: Path,
) -> None:
    """Save in `folder` the two matrices, with the price predicted from them, `actual`.

    In the daily one, `X`, that of the day, from `price_h00` to `price_h23`, and in the
    hourly one, `rows`, that of the hour, `price`; and, with a reference, that of the
    day of each row, `reference`, from which the family predicts the distance. One that
    is already there is not written again: a pass that is continued is of the same
    matrices that began it.
    """
    import numpy as np

    from xai_epf.shared.calendar.hours_per_day import HOURS_PER_DAY
    from xai_epf.shared.information_sets.information import PRICE

    daily = X.join(actual.add_prefix(f"{PRICE}_"))
    hourly = rows.assign(**{PRICE: actual.to_numpy().ravel()})
    if reference is not None:
        daily = daily.assign(reference=reference)
        hourly = hourly.assign(reference=np.repeat(reference.to_numpy(), HOURS_PER_DAY))
    for name, frame in (("daily", daily), ("hourly", hourly)):
        path = folder / _MATRIX.format(name=name)
        if not door.exists(path):
            door.write(path, frame.to_csv(index_label=_DAY, lineterminator="\n"))
