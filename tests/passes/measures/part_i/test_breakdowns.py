"""The tests of the rMAE by hour, by year and by decile of the price."""

import math

import numpy as np
import pytest

from tests.passes.measures.part_i.forecasts import at_hours, forecast, rising
from tests.passes.measures.told import value
from xai_epf.passes.measures.part_i import breakdowns

_COPY = "naive_previous_week"
# From 0 to 100, ten a decile.
_LIMITS = np.linspace(0, 100, 11)


@pytest.mark.formula(of=breakdowns.rows)
def test_the_rmae_of_an_hour_is_of_its_errors_alone() -> None:
    """The rMAE of an hour is its MAE over the copy's at that hour."""
    days, price = ["2019-01-01", "2019-01-02"], rising([50, 50])
    error = np.concatenate([at_hours(1.0, h05=3.0), at_hours(1.0, h05=-5.0)])
    copied = np.concatenate([at_hours(1.0, h05=6.0), at_hours(1.0, h05=10.0)])
    rows = breakdowns.rows(
        "dnn",
        {0: forecast(days, price, error)},
        _COPY,
        {0: forecast(days, price, copied)},
        _LIMITS,
    )
    found = value(rows, "rmae", hour=5, seed=0)
    assert found == pytest.approx(((3 + 5) / 2) / ((6 + 10) / 2))


def _by_year(at: int | None) -> list[float]:
    """Return the rMAE of 2019 and of 2020 at a seed, or over them with none.

    The two seeds are one of 2019 and 2020 and one of 2020.

    The errors are 1 in 2019, and in 2020 3 and 5; those of the copy, 2, 4 and 8.
    """
    from tests.passes.measures.part_i.forecasts import by_day

    first, second = ["2019-12-31", "2020-01-01"], ["2020-01-01", "2020-01-02"]
    price = rising([50, 50])
    rows = breakdowns.rows(
        "dnn",
        {
            0: forecast(first, price, by_day([1.0, 3.0])),
            1: forecast(second, price, by_day([5.0, 5.0])),
        },
        _COPY,
        {
            0: forecast(first, price, by_day([2.0, 4.0])),
            1: forecast(second, price, by_day([8.0, 8.0])),
        },
        _LIMITS,
    )
    return [
        value(rows, "rmae_year", subject=year, seed=at) for year in ("2019", "2020")
    ]


@pytest.mark.formula(of=breakdowns.rows)
def test_the_rmae_of_a_year_is_of_its_days_alone() -> None:
    """The rMAE of a year is over the days of that year, at the seeds that have any."""
    assert _by_year(0) == pytest.approx([1 / 2, 3 / 4])
    assert _by_year(1) == pytest.approx([math.nan, 5 / 8], nan_ok=True)


@pytest.mark.formula(of=breakdowns.rows)
def test_the_rmae_of_a_part_is_averaged_over_the_seeds_that_have_it() -> None:
    """Over the seeds, the rMAE of a part is the mean of those with a row in it."""
    assert _by_year(None) == pytest.approx([1 / 2, (3 / 4 + 5 / 8) / 2])


@pytest.mark.formula(of=breakdowns.rows)
def test_a_price_on_a_limit_is_of_the_decile_that_begins_there() -> None:
    """The rMAE of a decile is of the prices from its lower limit to its upper one."""
    # A price of 0, one of 10, one of 100 and the rest of 55: of the deciles 1, 2, 10,
    # the last, and 6. The copy errs by 8 everywhere.
    price = at_hours(55.0, h00=0.0, h01=10.0, h02=100.0)
    error = at_hours(4.0, h00=1.0, h01=2.0, h02=3.0)
    day = ["2019-01-01"]
    rows = breakdowns.rows(
        "dnn",
        {0: forecast(day, price, error)},
        _COPY,
        {0: forecast(day, price, 8.0)},
        _LIMITS,
    )
    found = {
        decile: value(rows, "rmae_decile", subject=decile, seed=0)
        for decile in ("1", "2", "6", "10")
    }
    assert found == {"1": 1 / 8, "2": 2 / 8, "6": 4 / 8, "10": 3 / 8}
    # No seed has a price of the third.
    assert math.isnan(value(rows, "rmae_decile", subject="3", seed=None))


@pytest.mark.formula(of=breakdowns.price_limits)
def test_the_deciles_are_of_each_day_once() -> None:
    """The limits split the prices of all the test days, each day counted once."""
    # Two days, of the prices 1 to 24 and 25 to 48, the first tested by both seeds:
    # the tenth k of 48 values falls k · 47 / 10 past the first.
    first, second = np.arange(1.0, 25.0), np.arange(25.0, 49.0)
    found = breakdowns.price_limits(
        [
            forecast(["2019-01-01", "2019-01-05"], np.stack([first, second]), 0.0),
            forecast(["2019-01-01"], first, 0.0),
        ]
    )
    assert found == pytest.approx([1 + tenth * 47 / 10 for tenth in range(11)])
