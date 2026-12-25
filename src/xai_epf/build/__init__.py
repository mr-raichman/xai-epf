"""The dataset, `output/data/dataset.csv`, made of the downloaded files of ESIOS."""

import datetime as dt
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple

import pandas as pd

from xai_epf import Refusal
from xai_epf.build import esios
from xai_epf.door import Door
from xai_epf.outside import hashlib, json, sys
from xai_epf.shared import counted, paths
from xai_epf.shared.information_sets import information
from xai_epf.shared.paths import KEYS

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


class _Indicator(NamedTuple):
    """How ESIOS serves an indicator: its number, and how it aggregates it each hour.

    `average` or `sum`, its `time_agg`; the geography taken of it and, with `only`,
    whether it must be the only one of the file or, without, whether it is chosen among
    those it carries; and the name of the indicator that serves as its anchor, or
    `None`.
    """

    id: int
    aggregation: str
    geography: str
    only: bool
    anchor: str | None


def _span(sets: dict[str, information.Resolved]) -> tuple[dt.date, dt.date]:
    """Return the first and the last day that are downloaded and that the dataset has.

    It is the period and, before it, the longest lag of the resolved information sets,
    `sets` by their names, those of the reference included, or, if it is shorter, the
    week that the naive forecast copies of the week before.
    """
    from xai_epf.parameters import DEVELOPMENT
    from xai_epf.shared.calendar.days_per_week import DAYS_PER_WEEK
    from xai_epf.shared.information_sets.information import REFERENCE_LAG

    lags = [
        lag for one in sets.values() for read in one.series.values() for lag in read
    ]
    lags += [REFERENCE_LAG for one in sets.values() if one.reference]
    before = dt.timedelta(days=max([*lags, DAYS_PER_WEEK]))
    return DEVELOPMENT[0] - before, DEVELOPMENT[1]


def _in_dataset(sets: dict[str, information.Resolved]) -> dict[str, list[int]]:
    """Return the indicators of each series of the dataset, in the order of `SERIES`.

    They are the price, each series that some of the resolved information sets, `sets`,
    reads and the one that the reference weighs, if some set has one.
    """
    from xai_epf.shared.information_sets.information import PRICE, SERIES

    read = {PRICE} | {name for one in sets.values() for name in one.series}
    read |= {one.reference for one in sets.values() if one.reference}
    return {name: row.ids for name, row in SERIES.items() if name in read}


def _served(number: int, name: str, anchor: str | None) -> _Indicator:
    """Return the indicator `number` as ESIOS serves those of the kind `name`."""
    kind: information.Kind = information.KINDS[name]
    return _Indicator(number, kind.aggregation, kind.geography, kind.only, anchor)


def _asked(series: dict[str, list[int]]) -> dict[str, _Indicator]:
    """Return each indicator of the dataset's `series`, by the name of its folder.

    The anchor is the first, because `_indicators` must read it before the ones anchored
    to it.
    """
    return {
        _ANCHOR: _served(_ANCHOR_ID, "schedule", None),
        **{
            _FOLDER.format(series=name, id=number): _served(
                number,
                information.SERIES[name].kind,
                _ANCHOR if information.kind_of(name).anchored else None,
            )
            for name, ids in series.items()
            for number in ids
        },
    }


class _Contents(NamedTuple):
    """What the dataset is made of, whatever information set reads it.

    The first and the last day it has, `span`; each of its `series`, a column, with the
    indicators it sums; and each of the `indicators`, by the name of its folder.
    """

    span: tuple[dt.date, dt.date]
    series: dict[str, list[int]]
    indicators: dict[str, _Indicator]


def _contents() -> _Contents:
    """Return what the dataset is made of: one serves every information set."""
    sets = information.every()
    series = _in_dataset(sets)
    return _Contents(_span(sets), series, _asked(series))


def download(door: Door) -> None:
    """Download what each indicator still lacks, the command `xai-epf download`.

    If nothing is missing, it says so in a line without reading the key or asking ESIOS
    anything. If not, it writes to stderr a heading, how many files it downloaded of
    each indicator and each file that ESIOS refused. If there is any, it ends with a
    refusal that counts them.
    """
    span, _, indicators = _contents()
    lacking = {
        name: esios.missing(door, paths.DOWNLOADS / name, span) for name in indicators
    }
    if not any(lacking.values()):
        sys.tell(
            f"The {len(indicators)} indicators are already downloaded from {span[0]} "
            f"to {span[1]}"
        )
        return
    key = _api_key(door, "ESIOS_KEY")
    sys.tell("Downloading the data from ESIOS\n")
    refused = []
    for name, indicator in indicators.items():
        number, aggregation = indicator.id, indicator.aggregation
        refused += _refused(door, name, number, aggregation, lacking[name], key)
    if refused:
        files = counted.with_first(
            len(refused), "file", "files", paths.relative(refused[0])
        )
        raise Refusal(f"could not download {files}")


def _refused(
    door: Door,
    name: str,
    number: int,
    aggregation: str,
    years: list[tuple[str, dt.date, dt.date]],
    key: str,
) -> list[Path]:
    """Return the files ESIOS refused of what an indicator, `name`, still lacks.

    It downloads the others of `years`, those it lacks, and says how many they are and
    each one refused.
    """
    written, failed = _fetch(
        door, number, aggregation, paths.DOWNLOADS / name, years, key
    )
    for path, status in failed:
        sys.tell(f"error: could not download {paths.relative(path)}: HTTP {status}")
    files = counted.counted(written, "file downloaded", "files downloaded")
    sys.tell(f"{name}: {files}")
    return [path for path, _ in failed]


def _indicators(
    door: Door,
    directory: Path,
    asked: dict[str, _Indicator],
    span: tuple[dt.date, dt.date],
) -> tuple[dict[str, pd.DataFrame], dict[Path, str]]:
    """Read each indicator `asked` of `directory` in days by hours, by its name.

    It also returns the digest of each file read, a year of `span` each. An anchor must
    precede in `asked` the indicators anchored to it. An indicator that the reader
    refuses is refused with its name, and so is one without any value of its geography
    in the years read, without interpreting why.
    """
    from xai_epf.build import hourly

    anchors = {indicator.anchor for indicator in asked.values()} - {None}
    published, frames, read = {}, {}, {}
    for name, indicator in asked.items():
        found, digests = _values(door, esios.files(door, directory / name, span))
        read |= digests
        try:
            values = _admissible(found, indicator.geography, only=indicator.only)
        except Refusal as refusal:
            raise Refusal(f"the indicator {name} has {refusal}") from None
        # Without any value, an anchored indicator would not have the anchor's zeros,
        # and one that is not would make `_series` fail.
        if not values:
            raise Refusal(f"the indicator {name} has no value")
        if name in anchors:
            published[name] = set(hourly.instants(values))
        anchor = published[indicator.anchor] if indicator.anchor else None
        try:
            frames[name] = hourly.hourly(values, anchor)
        except Refusal as refusal:
            raise Refusal(f"the indicator {name} has {refusal}") from None
    return frames, read


def _series(
    frames: dict[str, pd.DataFrame],
    series: dict[str, list[int]],
    span: tuple[dt.date, dt.date],
) -> dict[str, pd.DataFrame]:
    """Return each of the dataset's `series` in days by hours, within `span`.

    `frames` are the indicators, by the name of their folder.
    """
    return {
        name: _summed(
            [frames[_FOLDER.format(series=name, id=number)] for number in ids], span
        )
        for name, ids in series.items()
    }


def _summed(parts: list[pd.DataFrame], span: tuple[dt.date, dt.date]) -> pd.DataFrame:
    """Return a series, the sum of its indicators, `parts`, in days by hours.

    It goes from its first day within `span` to the last without any day missing: a day
    that none of its indicators published, like that of the blackout, is left empty.
    """
    total = sum(parts[1:], parts[0])
    total = total.loc[pd.Timestamp(span[0]) : pd.Timestamp(span[1])]
    return total.reindex(
        pd.date_range(total.index[0], total.index[-1], freq="D", name="day")
    )


def _gaps(name: str) -> pd.DatetimeIndex:
    """Return the hours of a series that the source did not publish."""
    if information.kind_of(name).anchored:
        return _BLACKOUT
    return pd.DatetimeIndex([])


def _table(found: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the dataset, a row per local day and hour and a column per series.

    It goes from the first day that some series has to the last, and each column is
    empty outside the stretch of its series.
    """
    from xai_epf.build import hourly_rows

    days = pd.date_range(
        min(frame.index[0] for frame in found.values()),
        max(frame.index[-1] for frame in found.values()),
        freq="D",
    )
    day, hour = hourly_rows.written(days)
    rows = pd.DataFrame({_DAY: day, _HOUR: hour})
    for name, frame in found.items():
        rows[name] = frame.reindex(days).to_numpy().ravel()
    return rows


def _write(door: Door, rows: pd.DataFrame, read: dict[Path, str]) -> None:
    """Write the dataset and its record, if it passes the checks.

    What the file will hold is checked, read as the models read it, before it is
    written, so that a refused dataset leaves the previous one as it was. The record
    carries the digest of each file of `read`, by its path under `output/downloads/`,
    and that of the dataset.
    """
    from xai_epf.door import tabled

    content = rows.to_csv(index=False, lineterminator="\n").encode()
    _check(
        tabled(content).set_index([_DAY, _HOUR]),
        {name: _gaps(name) for name in rows.columns.drop([_DAY, _HOUR])},
    )
    door.write(paths.DATASET, content)
    record = {
        "files": {
            path.relative_to(paths.DOWNLOADS).as_posix(): digest
            for path, digest in sorted(read.items())
        },
        "dataset": hashlib.hexdigest([content]),
    }
    json.write(door, paths.DATASET_RECORD, record)


def main(door: Door) -> None:
    """Make the dataset, the command `xai-epf dataset`.

    It checks it and writes it, and saves its figures and the outlier study of each
    series. It refuses what the reader of ESIOS or the checks refuse.
    """
    from xai_epf.build import figures, outliers, series_figure, title

    contents = _contents()
    frames, read = _indicators(
        door, paths.DOWNLOADS, contents.indicators, contents.span
    )
    found = _series(frames, contents.series, contents.span)
    _write(door, _table(found), read)
    for name, frame in found.items():
        series_figure.draw(door, name, frame)
        figures.histograms(door, name, frame)
        scores = outliers.report(door, name, frame)
        outliers.draw(door, name, title.title(name), frame, *scores)


def _inconsistent(detail: str) -> Refusal:
    """Return the refusal of a dataset that is not consistent, for the reason given."""
    return Refusal(f"the dataset is not consistent: {detail}")


def _check(table: pd.DataFrame, gaps: dict[str, pd.DatetimeIndex]) -> None:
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
    import numpy as np

    from xai_epf.shared.calendar.hours_per_day import HOURS_PER_DAY

    days = pd.to_datetime(table.index.get_level_values(0), format="%Y-%m-%d")
    hours = table.index.get_level_values(1)
    repeated = int(table.index.duplicated().sum())
    if repeated:
        raise _inconsistent(
            counted.counted(
                repeated,
                "row repeats a day and an hour",
                "rows repeat a day and an hour",
            )
        )
    if not table.index.is_monotonic_increasing:
        raise _inconsistent("the rows are not in order")
    present = days.unique()
    missing = pd.date_range(present[0], present[-1], freq="D").difference(present)
    if len(missing):
        span = f"from {present[0].date()} to {present[-1].date()}"
        raise _inconsistent(
            counted.with_first(
                len(missing),
                f"day with no row {span}",
                f"days with no row {span}",
                missing[0].date(),
            )
        )
    outside = int((~np.isin(hours, np.arange(HOURS_PER_DAY))).sum())
    if outside:
        wrong_hour = f"an hour outside 0 to {HOURS_PER_DAY - 1}"
        raise _inconsistent(
            counted.counted(
                outside, f"row with {wrong_hour}", f"rows with {wrong_hour}"
            )
        )
    counts = days.value_counts()
    short = counts.index[counts != HOURS_PER_DAY].sort_values()
    if len(short):
        raise _inconsistent(
            counted.with_first(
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
            raise _inconsistent(f"the series {name} has no value")
        span = (days >= days[found[0]]) & (days <= days[found[-1]])
        absent = instants[span & np.isnan(values)].difference(gaps[name])
        if len(absent):
            values_absent = counted.with_first(
                len(absent),
                "absent value",
                "absent values",
                f"at {absent[0]:%Y-%m-%d %H:%M}",
            )
            raise _inconsistent(f"the series {name} has {values_absent}")


def _api_key(door: Door, name: str, path: Path = KEYS) -> str:
    """Return the value of the line `name=<value>` of the keys file, `path`.

    It refuses a file that does not exist or that does not have the line.
    """
    from xai_epf.shared.paths import relative

    try:
        lines = door.read_text(path).splitlines()
    except FileNotFoundError:
        raise Refusal(
            f"{relative(path)} does not exist; create it with the line {name}=<key>"
        ) from None
    for line in lines:
        found, separator, value = line.partition("=")
        if separator and found.strip() == name and value.strip():
            return value.strip()
    raise Refusal(f"{relative(path)} has no line {name}=<key>")


def _fetch(
    door: Door,
    number: int,
    aggregation: str,
    folder: Path,
    years: list[tuple[str, dt.date, dt.date]],
    key: str,
) -> tuple[int, list[tuple[Path, int]]]:
    """Download into `folder` each year of an indicator it does not hold complete.

    They are `years`, as `esios.missing` returns them, and `key` the key of ESIOS. It
    saves the answer as it arrives, with the `aggregation` of the hours that the
    indicator `number` asks for. It returns how many files it wrote and, of each year
    that ESIOS refused, the path and the HTTP status.
    """
    from xai_epf.outside import requests

    # ESIOS interprets the dates in local time.
    queries = [(first, last, folder / f"{name}.json") for name, first, last in years]
    refused = requests.fetched(door, key, number, aggregation, queries)
    return len(queries) - len(refused), refused


def _values(
    door: Door, files: Sequence[Path]
) -> tuple[list[dict[str, Any]], dict[Path, str]]:
    """Return all the values of the downloaded files of an indicator, `files`.

    It also returns the digest of what each file held, by the file.
    """
    values, digests = [], {}
    for path in files:
        content = door.read_once(path)
        values += json.decoded(content)["indicator"]["values"]
        digests[path] = hashlib.hexdigest([content])
    return values, digests


def _admissible(
    values: list[dict[str, Any]], geography: str, *, only: bool
) -> list[dict[str, Any]]:
    """Return the values of the indicator's `geography`.

    With `only`, it refuses values that carry any other geography: it means that ESIOS
    no longer serves the indicator as the table says, and what would be chosen of it
    could be another thing with the same name. Without `only`, it chooses the geography
    among those that the values carry, like those of the price, which carry six.
    """
    if only:
        others = {value["geo_name"] for value in values} - {geography}
        if others:
            raise Refusal(
                f"other geographies besides {geography}: {', '.join(sorted(others))}"
            )
    return [value for value in values if value["geo_name"] == geography]
