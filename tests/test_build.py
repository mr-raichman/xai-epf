import pandas as pd
import pytest

from xai_epf import Refusal, build
from xai_epf.build import esios

DAYS = pd.date_range("2024-03-04", periods=3, freq="D", name="day")


def test_each_series_is_the_sum_of_its_indicators():
    """A series that lost an indicator would still have the shape of a series."""
    from xai_epf.shared.calendar.hour_columns import HOUR_COLUMNS

    # Each indicator is worth its ESIOS number at every hour.
    frames = {
        name: pd.DataFrame(float(indicator.id), index=DAYS, columns=HOUR_COLUMNS)
        for name, indicator in build._INDICATORS.items()
    }
    found = build._series(frames)
    assert (found["nuclear_sched"] == 4.0).all().all()
    assert (found["gas_sched"] == 9.0 + 11.0 + 17.0).all().all()
    assert (found["coal_sched"] == 7.0 + 8.0).all().all()
    assert (found["hydro_sched"] == 1.0 + 2.0 + 3.0 + 25.0).all().all()


def test_every_schedule_indicator_is_asked_for_the_hours_sum(monkeypatch):
    # An indicator of the schedule is named by the kind of its series, `_sched`, before
    # its number.
    asked = {}
    monkeypatch.setattr(esios, "missing", lambda folder, span: [folder])
    monkeypatch.setattr(build, "_api_key", lambda name: None)
    monkeypatch.setattr(
        build,
        "_fetch",
        lambda indicator, folder, span, key: (
            asked.__setitem__(folder.name, indicator.aggregation) or (0, [])
        ),
    )
    build.download()
    assert set(asked) == set(build._INDICATORS)
    assert {name for name, aggregation in asked.items() if aggregation == "sum"} == {
        name for name in asked if name.rsplit("_", 1)[0].endswith("_sched")
    }


def test_a_forecast_served_for_another_geography_too_is_refused():
    values = [
        {"datetime": "2024-03-05T00:00:00.000+01:00", "value": value, "geo_name": name}
        for value, name in ((25000.0, "Península"), (5000.0, "Portugal"))
    ]
    with pytest.raises(Refusal, match="geographies"):
        build._admissible(values, build._INDICATORS["demand_fcst_1775"])


def test_an_indicator_with_no_value_is_refused_by_name(tmp_path, monkeypatch):
    """With no value, an anchored indicator did not get the zeros of the anchor."""
    import json

    monkeypatch.setattr(
        build,
        "_INDICATORS",
        {
            "anchor": build._Indicator(12, "sum", "Península", True, None),
            "anchored": build._Indicator(4, "sum", "Península", True, "anchor"),
        },
    )
    held = {
        "anchor": [
            {
                "datetime": "2024-03-05T00:00:00.000+01:00",
                "value": 1.0,
                "geo_name": "Península",
            }
        ],
        "anchored": [],
    }
    for name, values in held.items():
        (tmp_path / name).mkdir()
        for year in esios._years(build._SPAN):
            (tmp_path / name / f"{year}.json").write_text(
                json.dumps({"indicator": {"values": values if year == 2024 else []}}),
                encoding="utf-8",
            )
    with pytest.raises(Refusal, match="^the indicator anchored has no value$"):
        build._indicators(tmp_path)
