import datetime

import pandas as pd
import pytest

from xai_epf import Refusal
from xai_epf.build.hourly import _repair_dst, hourly

MARKET_TIMEZONE = "Europe/Madrid"

# 2024-10-27, actual demand (1293): the first 02:00 carries `datetime_utc` 01:00Z, which
# is that of the second.
AUTUMN = [
    {
        "datetime": "2024-10-27T00:00:00.000+02:00",
        "datetime_utc": "2024-10-26T22:00:00Z",
        "value": 21063.17,
    },
    {
        "datetime": "2024-10-27T01:00:00.000+02:00",
        "datetime_utc": "2024-10-26T23:00:00Z",
        "value": 19838.75,
    },
    {
        "datetime": "2024-10-27T02:00:00.000+02:00",
        "datetime_utc": "2024-10-27T01:00:00Z",
        "value": 18956.5,
    },
    {
        "datetime": "2024-10-27T02:00:00.000+01:00",
        "datetime_utc": "2024-10-27T01:00:00Z",
        "value": 18397.92,
    },
    {
        "datetime": "2024-10-27T03:00:00.000+01:00",
        "datetime_utc": "2024-10-27T02:00:00Z",
        "value": 18044.67,
    },
]

# 2025-03-30, actual demand (1293): from 01:00 it goes to 03:00.
SPRING = [
    {"datetime": "2025-03-30T00:00:00.000+01:00", "value": 22541.08},
    {"datetime": "2025-03-30T01:00:00.000+01:00", "value": 21072.33},
    {"datetime": "2025-03-30T03:00:00.000+02:00", "value": 20130.58},
]

# 2025-10-01, Spanish price (600) asked without `time_trunc`, which ESIOS serves by
# quarters of an hour.
QUARTERS = [
    {"datetime": "2025-10-01T00:00:00.000+02:00", "value": 105.1},
    {"datetime": "2025-10-01T00:15:00.000+02:00", "value": 104.24},
    {"datetime": "2025-10-01T00:30:00.000+02:00", "value": 102.28},
    {"datetime": "2025-10-01T00:45:00.000+02:00", "value": 102.0},
]

# 2024-03-09, available nuclear power in València (474): the last value is that of
# 01:00, and at 02:00 it stops being published, as in a refuelling outage.
NUCLEAR = [{"datetime": "2024-03-09T01:00:00.000+01:00", "value": 1063.9}]


def hours_of(*days):
    """Return in UTC the local hours of `days`, those an anchor publishes."""
    return {
        instant.tz_convert("UTC")
        for day in days
        for instant in pd.date_range(
            pd.Timestamp(day).tz_localize(MARKET_TIMEZONE), periods=24, freq="h"
        )
    }


def rest_of_day(day, known, value=0.0):
    """Complete with `value` the local hours of the day that are not in `known`."""
    start = pd.Timestamp(day).tz_localize(MARKET_TIMEZONE)
    slots = pd.date_range(
        start, start + pd.DateOffset(days=1), freq="h", inclusive="left"
    )
    taken = set(
        pd.to_datetime([v["datetime"] for v in known], format="ISO8601", utc=True)
    )
    return known + [
        {"datetime": slot.isoformat(), "value": value}
        for slot in slots
        if slot.tz_convert("UTC") not in taken
    ]


def test_autumn_keys_on_the_offset_and_merges_the_repeated_hour():
    day = hourly(rest_of_day(datetime.date(2024, 10, 27), AUTUMN)).iloc[0]
    assert list(day[:4]) == [
        21063.17,
        19838.75,
        pytest.approx((18956.5 + 18397.92) / 2),
        18044.67,
    ]


def test_spring_inserts_the_missing_hour():
    day = hourly(rest_of_day(datetime.date(2025, 3, 30), SPRING)).iloc[0]
    assert list(day[:4]) == [
        22541.08,
        21072.33,
        pytest.approx((21072.33 + 20130.58) / 2),
        20130.58,
    ]


def test_a_value_off_the_hour_is_refused_rather_than_dropped():
    with pytest.raises(Refusal, match="off the hour"):
        hourly(QUARTERS)


def test_two_values_at_one_instant_are_refused_rather_than_summed():
    repeated = NUCLEAR + [
        {"datetime": "2024-03-09T01:00:00.000+01:00", "value": 1063.9}
    ]
    with pytest.raises(Refusal, match="more than one value"):
        hourly(repeated)


def test_an_absent_hour_is_zero_only_where_the_anchor_published_it():
    """The blackout's hours, unpublished by the anchor, were zero in the schedule."""
    anchor = hours_of("2024-03-09")
    assert hourly(NUCLEAR, anchor).iloc[0]["h05"] == 0.0
    morning = {
        instant for instant in anchor if instant.tz_convert(MARKET_TIMEZONE).hour < 4
    }
    assert pd.isna(hourly(NUCLEAR, morning).iloc[0]["h05"])
    assert pd.isna(hourly(NUCLEAR, set()).iloc[0]["h05"])
    assert pd.isna(hourly(NUCLEAR).iloc[0]["h05"])


def test_before_and_past_its_days_a_series_is_zero_where_the_anchor_published():
    """The coal of the schedule stopped being published while the anchor went on.

    The gas with a steam turbine, also of the schedule, has no value there from
    2016-02-11 to 2025-10-15.
    """
    anchor = hours_of("2024-03-08", "2024-03-09", "2024-03-10")
    frame = hourly(NUCLEAR, anchor)
    assert list(frame.index) == list(pd.date_range("2024-03-08", periods=3, name="day"))
    assert (frame.loc["2024-03-08"] == 0.0).all()
    assert (frame.loc["2024-03-10"] == 0.0).all()


# 2025-03-30: 23 periods, without the local hour 02. First five Spanish prices.
SPRING_PRICES = [3.6, 3.2, 0.65, 0.1, 0.09]

# 2024-10-27: 25 periods; the third and the fourth are the local hour 02 repeated.
AUTUMN_PRICES = [87.71, 83.31, 82.23, 80.68, 81.3]


def test_a_normal_day_is_untouched():
    hours = list(range(24))
    assert _repair_dst(hours) == hours


def test_spring_inserts_the_mean_of_the_neighbours():
    repaired = _repair_dst(SPRING_PRICES + [0.0] * 18)
    assert len(repaired) == 24
    assert repaired[:4] == [3.6, 3.2, pytest.approx((3.2 + 0.65) / 2), 0.65]


def test_autumn_merges_the_two_auctions_of_the_repeated_hour():
    repaired = _repair_dst(AUTUMN_PRICES + [0.0] * 20)
    assert len(repaired) == 24
    assert repaired[:4] == [87.71, 83.31, pytest.approx((82.23 + 80.68) / 2), 81.3]


def test_the_repair_only_moves_the_third_hour():
    day = [float(h) for h in range(23)]
    repaired = _repair_dst(day)
    assert repaired[:2] == day[:2]
    assert repaired[3:] == day[2:]


def test_an_unknown_length_fails_loudly():
    with pytest.raises(ValueError) as raised:
        _repair_dst([0.0] * 20)
    assert not isinstance(raised.value, Refusal)


def test_a_year_missing_from_a_download_is_refused(tmp_path):
    """A year missing from an indicator of the schedule was read as a year of zeros."""
    from xai_epf.build.esios import files

    for year in (2018, 2020):
        (tmp_path / f"{year}.json").write_text("{}", encoding="utf-8")
    span = (datetime.date(2018, 12, 25), datetime.date(2020, 9, 28))
    with pytest.raises(Refusal, match="^1 year missing in .*, 2019; download with "):
        files(tmp_path, span)
    (tmp_path / "2019.json").write_text("{}", encoding="utf-8")
    assert [path.stem for path in files(tmp_path, span)] == ["2018", "2019", "2020"]
