"""The files whose rows a `day` column names: the dataset read, the matrices written."""

from epf.shared import paths

_DAY = "day"

# Each matrix the models of a pass read, the daily one and the hourly one, at the top of
# the pass.
_MATRIX = "matrix_{name}.csv"


def _refuse_stale():
    """Refuse a dataset that is not there or that is not that of the current files.

    The files it read must be as they were, and `dataset.csv` as it was written. A
    download writes again the file of each year that is not complete yet, so that a
    download not followed by `epf dataset` is refused too.
    """
    from epf import Refusal
    from epf.outside import json
    from epf.shared import file_digest

    again = 'recreate with "uv run epf dataset"'
    if not (paths.DATASET.is_file() and paths.DATASET_RECORD.is_file()):
        raise Refusal(
            f"no dataset in {paths.relative(paths.DATA)}/; create with "
            f'"uv run epf dataset"'
        )
    record = json.read(paths.DATASET_RECORD)
    changed = [
        name
        for name, digest in record["files"].items()
        if not (paths.DOWNLOADS / name).is_file()
        or file_digest.digest(paths.DOWNLOADS / name) != digest
    ]
    if changed:
        first = paths.relative(paths.DOWNLOADS / changed[0])
        counted = (
            f"1 of the downloaded files it read has changed or is not there, {first}"
            if len(changed) == 1
            else f"{len(changed)} of the downloaded files it read have changed or are "
            f"not there, the first {first}"
        )
        raise Refusal(f"the dataset is stale: {counted}; {again}")
    if file_digest.digest(paths.DATASET) != record["dataset"]:
        raise Refusal(
            f"{paths.relative(paths.DATASET)} has changed since it was made; {again}"
        )


def series():
    """Read each series of the dataset, by its name, in days by hours.

    Each one goes from the first to the last day with any value: an empty day outside
    the stretch of a series would make a row with the price to predict absent. It
    refuses a dataset that is not there or that is stale.
    """
    import pandas as pd

    from epf.shared.calendar.calendar_columns import HOUR
    from epf.shared.calendar.hour_columns import HOUR_COLUMNS

    _refuse_stale()
    # `round_trip`, the only pandas reader that returns exactly what was written: the
    # default one changes `0.1 + 0.2`.
    table = pd.read_csv(paths.DATASET, float_precision="round_trip", encoding="utf-8")
    wide = table.pivot(index=_DAY, columns=HOUR)
    days = pd.DatetimeIndex(pd.to_datetime(wide.index, format="%Y-%m-%d"), name=_DAY)
    found = {}
    for name in table.columns.drop([_DAY, HOUR]):
        frame = pd.DataFrame(wide[name].to_numpy(), index=days, columns=HOUR_COLUMNS)
        present = frame.index[frame.notna().any(axis="columns")]
        found[name] = frame.loc[present[0] : present[-1]]
    return found


def write(found, folder):
    """Save in `folder` the two matrices, `found`, with the price predicted from them.

    In the daily one, that of the day, from `price_h00` to `price_h23`, and in the
    hourly one, that of the hour, `price`; and, with a reference, that of the day of
    each row, `reference`, from which the family predicts the distance. One that is
    already there is not written again: a pass that is continued is of the same matrices
    that began it.
    """
    import numpy as np

    from epf.shared.calendar.hours_per_day import HOURS_PER_DAY
    from epf.shared.information_sets.information import PRICE
    from epf.shared.whole_files import write_whole

    X, rows = found.daily[0], found.hourly[0]
    daily = X.join(found.actual.add_prefix(f"{PRICE}_"))
    hourly = rows.assign(**{PRICE: found.actual.to_numpy().ravel()})
    if found.reference is not None:
        daily = daily.assign(reference=found.reference)
        hourly = hourly.assign(
            reference=np.repeat(found.reference.to_numpy(), HOURS_PER_DAY)
        )
    for name, frame in (("daily", daily), ("hourly", hourly)):
        path = folder / _MATRIX.format(name=name)
        if not path.exists():
            write_whole.write_whole(
                path, frame.to_csv(index_label=_DAY, lineterminator="\n")
            )
