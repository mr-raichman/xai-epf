"""The dataset, `output/data/dataset.csv`, made of the downloaded files of ESIOS."""

import collections

import numpy as np
import pandas as pd

from epf import Refusal
from epf.shared.information_sets import information
from epf.shared import paths
from epf.build import esios
from epf.shared.calendar.hours_per_day import HOURS_PER_DAY
from epf.shared.information_sets.information import KINDS
from epf.outside import json
from epf.shared.paths import KEYS

# The two columns that say which local day and which hour each row is.
_DAY, _HOUR = "day", "hour"

# The folder of each indicator in `output/downloads/`, that of its series and its
# number.
_FOLDER = "{series}_{id}"

# The scheduled wind, which is never zero, is the schedule's anchor: an hour that the
# anchor publishes and an indicator of the schedule does not is zero in it, also before
# the indicator's first day and past its last. It is no series.
_ANCHOR_ID = 12
_ANCHOR = _FOLDER.format(series="wind_sched", id=_ANCHOR_ID)

# The hours of the blackout, which ESIOS publishes in no indicator of the schedule, the
# anchor included. It is the only gap that is declared, and it is not filled.
_BLACKOUT = pd.date_range("2025-04-28 12:00", "2025-04-29 23:00", freq="h")

# How ESIOS serves an indicator: its number; how the server aggregates it each hour,
# `average` or `sum`, its `time_agg`; the geography taken of it and, with `only`,
# whether it must be the only one of the file or, without, whether it is chosen among
# those it carries; and the name of the indicator that serves as its anchor, or `None`.
_Indicator = collections.namedtuple(
    "_Indicator", "id aggregation geography only anchor"
)


def _span(sets):
    """Return the first and the last day that are downloaded and that the dataset has.

    It is the period and, before it, the longest lag of the resolved information sets,
    `sets`, those of the reference included, or, if it is shorter, the week that the
    naive forecast copies of the week before.
    """
    import datetime

    from epf.shared.calendar.days_per_week import DAYS_PER_WEEK
    from epf.shared.information_sets.information import REFERENCE_LAG
    from epf.parameters import DEVELOPMENT

    lags = [
        lag for one in sets.values() for read in one.series.values() for lag in read
    ]
    lags += [REFERENCE_LAG for one in sets.values() if one.reference]
    before = datetime.timedelta(days=max([*lags, DAYS_PER_WEEK]))
    return DEVELOPMENT[0] - before, DEVELOPMENT[1]


_SPAN = _span(information.every())


def _in_dataset():
    """Return each series of the dataset, in the order of `SERIES`.

    They are the price, each series that some information set reads and the one that the
    reference weighs, if some set has one.
    """
    from epf.shared.information_sets.information import PRICE, SERIES, every

    sets = every().values()
    read = {PRICE} | {name for one in sets for name in one.series}
    read |= {one.reference for one in sets if one.reference}
    return {name: row for name, row in SERIES.items() if name in read}


# Each series of the dataset, a column.
_SERIES = _in_dataset()


def _declared():
    """Return each indicator, by the name of its folder, as ESIOS serves it.

    The anchor is the first, because `_indicators` must read it before the ones anchored
    to it.
    """
    schedule = KINDS["schedule"]
    found = {
        _ANCHOR: _Indicator(
            _ANCHOR_ID, schedule.aggregation, schedule.geography, schedule.only, None
        )
    }
    for name, row in _SERIES.items():
        kind = KINDS[row.kind]
        for number in row.ids:
            found[_FOLDER.format(series=name, id=number)] = _Indicator(
                number,
                kind.aggregation,
                kind.geography,
                kind.only,
                _ANCHOR if kind.anchored else None,
            )
    return found


_INDICATORS = _declared()


def download():
    """Download what each indicator still lacks, the command `epf download`.

    If nothing is missing, it says so in a line without reading the key or asking ESIOS
    anything. If not, it writes to stderr a heading, how many files it downloaded of
    each indicator and each file that ESIOS refused. If there is any, it ends with a
    refusal that counts them.
    """
    from epf.outside import sys

    if not any(esios.missing(paths.DOWNLOADS / name, _SPAN) for name in _INDICATORS):
        sys.tell(
            f"The {len(_INDICATORS)} indicators are already downloaded from {_SPAN[0]} "
            f"to {_SPAN[1]}"
        )
        return
    key = _api_key("ESIOS_KEY")
    sys.tell("Downloading the data from ESIOS")
    sys.tell()
    refused = []
    for name, indicator in _INDICATORS.items():
        written, failed = _fetch(indicator, paths.DOWNLOADS / name, _SPAN, key)
        for path, status in failed:
            sys.tell(f"error: could not download {paths.relative(path)}: HTTP {status}")
        files = "file downloaded" if written == 1 else "files downloaded"
        sys.tell(f"{name}: {written} {files}")
        refused += [path for path, _ in failed]
    if refused:
        first = paths.relative(refused[0])
        raise Refusal(
            f"could not download 1 file, {first}"
            if len(refused) == 1
            else f"could not download {len(refused)} files, the first {first}"
        )


def _indicators(directory):
    """Read each indicator of `directory` in days by hours, by its name.

    It also returns the files read. An anchor must precede in `_INDICATORS` the
    indicators anchored to it. An indicator that the reader refuses is refused with its
    name, and so is one without any value of its geography in the years read, without
    interpreting why.
    """
    from epf.build import hourly

    anchors = {indicator.anchor for indicator in _INDICATORS.values()} - {None}
    published, frames, read = {}, {}, []
    for name, indicator in _INDICATORS.items():
        found = esios.files(directory / name, _SPAN)
        try:
            values = _admissible(_values(found), indicator)
        except Refusal as refusal:
            raise Refusal(f"the indicator {name} has {refusal}") from None
        # Without any value, an anchored indicator would not have the anchor's zeros,
        # and one that is not would make `_series` fail.
        if not values:
            raise Refusal(f"the indicator {name} has no value")
        if name in anchors:
            published[name] = _published_instants(values)
        anchor = published[indicator.anchor] if indicator.anchor else None
        try:
            frames[name] = hourly.hourly(values, anchor)
        except Refusal as refusal:
            raise Refusal(f"the indicator {name} has {refusal}") from None
        read += found
    return frames, read


def _series(frames):
    """Return each series, the sum of its indicators, in days by hours.

    `frames` are the indicators, by the name of their folder. Each series goes from its
    first day within `_SPAN` to the last without any day missing: a day that none of
    its indicators published, like that of the blackout, is left empty in it.
    """
    found = {}
    for name, row in _SERIES.items():
        parts = [frames[_FOLDER.format(series=name, id=number)] for number in row.ids]
        total = sum(parts[1:], parts[0])
        total = total.loc[pd.Timestamp(_SPAN[0]) : pd.Timestamp(_SPAN[1])]
        found[name] = total.reindex(
            pd.date_range(total.index[0], total.index[-1], freq="D", name="day")
        )
    return found


def _gaps(name):
    """Return the hours of a series that the source did not publish."""
    if KINDS[_SERIES[name].kind].anchored:
        return _BLACKOUT
    return pd.DatetimeIndex([])


def _table(found):
    """Return the dataset, a row per local day and hour and a column per series.

    It goes from the first day that some series has to the last, and each column is
    empty outside the stretch of its series.
    """
    days = pd.date_range(
        min(frame.index[0] for frame in found.values()),
        max(frame.index[-1] for frame in found.values()),
        freq="D",
    )
    rows = pd.DataFrame(
        {
            _DAY: days.repeat(HOURS_PER_DAY).strftime("%Y-%m-%d"),
            _HOUR: np.tile(np.arange(HOURS_PER_DAY), len(days)),
        }
    )
    for name, frame in found.items():
        rows[name] = frame.reindex(days).to_numpy().ravel()
    return rows


def _write(rows, read):
    """Write the dataset and its record, if it passes the checks.

    The written file is checked, read as the models read it, before it bears its name,
    so that a refused dataset leaves the previous one as it was. The record carries the
    fingerprint of each file of `read`, by its path under `output/downloads/`, and that
    of the dataset.
    """
    from epf.shared import file_digest
    from epf.shared.whole_files import partial_file

    paths.DATA.mkdir(parents=True, exist_ok=True)
    partial = partial_file.partial(paths.DATASET)
    rows.to_csv(partial, index=False, lineterminator="\n", encoding="utf-8")
    _check(
        pd.read_csv(
            partial,
            index_col=[_DAY, _HOUR],
            float_precision="round_trip",
            encoding="utf-8",
        ),
        {name: _gaps(name) for name in _SERIES},
    )
    partial.replace(paths.DATASET)
    record = {
        "files": {
            path.relative_to(paths.DOWNLOADS).as_posix(): file_digest.digest(path)
            for path in sorted(read)
        },
        "dataset": file_digest.digest(paths.DATASET),
    }
    json.write(paths.DATASET_RECORD, record)


def main():
    """Make the dataset, the command `epf dataset`.

    It checks it and writes it, and saves its figures and the outlier study of each
    series. It refuses what the reader of ESIOS or the checks refuse.
    """
    from epf.build import figures, outliers, series_figure, title

    frames, read = _indicators(paths.DOWNLOADS)
    found = _series(frames)
    _write(_table(found), read)
    for name, frame in found.items():
        (paths.DATA_FIGURES / name).mkdir(parents=True, exist_ok=True)
        series_figure.draw(name, frame)
        figures.histograms(name, frame)
        outliers.draw(name, title.title(name), frame, *outliers.report(name, frame))


def _check(table, gaps):
    """Refuse the dataset if it is not consistent.

    `table` has a row per day and hour, with the day, `YYYY-MM-DD`, and the hour, from 0
    to 23, as index, and a column per series. `gaps` are, per series, the hours that the
    source did not publish: an absent value is admitted only in one of them, and it is
    looked for within the stretch of the series, from the first to the last day with
    some value, because outside it the series has nothing.

    The error of each check would later give a plausible number instead of failing: a
    repeated day and hour would double its weight, rows out of order or a missing day
    would shift the lags towards a day that is not the right one, a day without its 24
    hours would misalign the hours, and an absent value would propagate to the model.
    """

    def refused(detail):
        return Refusal(f"the dataset is not consistent: {detail}")

    def counted(count, one, many, first=None):
        """Return `3 days without 24 hours, the first 2020-03-29`, in the singular or the plural.

        `one` and `many` are the name in the singular and in the plural, and without
        `first` it does not say the first.
        """
        found = f"1 {one}" if count == 1 else f"{count} {many}"
        if first is None:
            return found
        return f"{found}, {first}" if count == 1 else f"{found}, the first {first}"

    days = pd.to_datetime(table.index.get_level_values(0), format="%Y-%m-%d")
    hours = table.index.get_level_values(1)
    repeated = int(table.index.duplicated().sum())
    if repeated:
        raise refused(
            counted(
                repeated,
                "row repeats a day and an hour",
                "rows repeat a day and an hour",
            )
        )
    if not table.index.is_monotonic_increasing:
        raise refused("the rows are not in order")
    present = days.unique()
    missing = pd.date_range(present[0], present[-1], freq="D").difference(present)
    if len(missing):
        span = f"from {present[0].date()} to {present[-1].date()}"
        raise refused(
            counted(
                len(missing),
                f"day with no row {span}",
                f"days with no row {span}",
                missing[0].date(),
            )
        )
    outside = int((~np.isin(hours, np.arange(HOURS_PER_DAY))).sum())
    if outside:
        wrong_hour = f"an hour outside 0 to {HOURS_PER_DAY - 1}"
        raise refused(
            counted(outside, f"row with {wrong_hour}", f"rows with {wrong_hour}")
        )
    counts = days.value_counts()
    short = counts.index[counts != HOURS_PER_DAY].sort_values()
    if len(short):
        raise refused(
            counted(
                len(short),
                f"day without {HOURS_PER_DAY} hours",
                f"days without {HOURS_PER_DAY} hours",
                short[0].date(),
            )
        )

    instants = days + pd.to_timedelta(hours, unit="h")
    for name in table.columns:
        values = table[name].to_numpy()
        found = np.flatnonzero(~np.isnan(values))
        if not len(found):
            raise refused(f"the series {name} has no value")
        span = (days >= days[found[0]]) & (days <= days[found[-1]])
        absent = instants[span & np.isnan(values)].difference(gaps[name])
        if len(absent):
            moment = f"{absent[0]:%Y-%m-%d %H:%M}"
            raise refused(
                f"the series {name} has 1 absent value, at {moment}"
                if len(absent) == 1
                else f"the series {name} has {len(absent)} absent values, the first at "
                f"{moment}"
            )


def _api_key(name, path=KEYS):
    """Return the value of the line `name=<value>` of the keys file, `path`.

    It refuses a file that does not exist or that does not have the line.
    """
    from epf.shared.paths import relative

    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        raise Refusal(
            f"{relative(path)} does not exist; create it with the line {name}=<key>"
        ) from None
    for line in lines:
        found, separator, value = line.partition("=")
        if separator and found.strip() == name and value.strip():
            return value.strip()
    raise Refusal(f"{relative(path)} has no line {name}=<key>")


def _fetch(indicator, folder, span, key):
    """Download into `folder` each year of an indicator that does not have a complete file there.

    The years are those of `span`, the first and the last day that are read, and `key`
    the key of ESIOS. It saves the answer as it arrives, with the aggregation of the
    hours that the indicator asks for. It returns how many files it wrote and, of each
    year that ESIOS refused, the path and the HTTP status.
    """
    import pathlib

    from epf.build.esios import missing
    from epf.outside import requests

    folder = pathlib.Path(folder)
    # ESIOS interprets the dates in local time.
    queries = [
        (first, last, folder / f"{name}.json")
        for name, first, last in missing(folder, span)
    ]
    refused = requests.fetched(key, indicator.id, indicator.aggregation, queries)
    return len(queries) - len(refused), refused


def _values(paths):
    """Return all the values of the downloaded files of an indicator, `paths`."""
    return [value for path in paths for value in json.read(path)["indicator"]["values"]]


def _admissible(values, indicator):
    """Return the values of the indicator's geography.

    With `only`, it refuses values that carry any other geography: it means that ESIOS
    no longer serves the indicator as the table says, and what would be chosen of it
    could be another thing with the same name. Without `only`, it chooses the geography
    among those that the values carry, like those of the price, which carry six.
    """
    if indicator.only:
        others = {value["geo_name"] for value in values} - {indicator.geography}
        if others:
            raise Refusal(
                f"other geographies besides {indicator.geography}: "
                f"{', '.join(sorted(others))}"
            )
    return [value for value in values if value["geo_name"] == indicator.geography]


def _published_instants(values):
    """Return the instants, in UTC, at which there is some value."""
    return set(
        pd.to_datetime(
            [value["datetime"] for value in values], format="ISO8601", utc=True
        )
    )
