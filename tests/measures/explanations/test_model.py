"""The tests of what the measures read of one explained model."""

import numpy as np
import pytest

from xai_epf.inputs.columns import CALENDAR, DAY_COUNTER, HOUR
from xai_epf.measures.explanations import model
from xai_epf.measures.explanations.model import Summary


def _summary(
    columns: list[str],
    groups: list[str],
    values: np.ndarray,
    inputs: np.ndarray | None = None,
    interactions: np.ndarray | None = None,
) -> Summary:
    """Return what is read of the contributions `values`, its columns selected."""
    found = model.summary(
        np.zeros_like(values) if inputs is None else inputs,
        np.array(columns),
        np.array(groups),
        interactions,
        "EUR/MWh",
        values,
        ["demand_fcst"],
        selection=True,
    )
    assert found is not None
    return found


def _two_rows() -> Summary:
    """Return what is read of two rows, at 1 and 3 GW of demand.

    By group, the demand contributes 2 and 6, the price 5 - 4 and -1 + 4, and the hour
    -1 and 1. Of the interactions of the demand, those with the price's two columns are
    1 and -3, and -1 and -2; and those with the hour, -1 and 1.
    """
    interactions = np.full((2, 4, 4), 50.0)
    interactions[:, 0] = [[40, 1, -3, -1], [40, -1, -2, 1]]
    return _summary(
        ["demand_fcst", "price_lag1_h00", "price_lag1_h01", HOUR],
        ["demand_fcst", "price_lag1", "price_lag1", CALENDAR],
        np.array([[2.0, 5.0, -4.0, -1.0], [6.0, -1.0, 4.0, 1.0]]),
        inputs=np.array([[1000.0, 0, 0, 0], [3000.0, 0, 0, 0]]),
        interactions=interactions,
    )


@pytest.mark.formula(of=model.summary)
def test_the_share_of_a_group_sums_its_columns_before_the_absolute_value() -> None:
    """A group's share is its mean absolute sum of columns, over that of them all."""
    demand, price, hour = (2 + 6) / 2, ((5 - 4) + (-1 + 4)) / 2, (1 + 1) / 2
    whole = demand + price + hour
    found = _two_rows()
    assert found.shares == pytest.approx(
        {
            "demand_fcst": demand / whole,
            "price_lag1": price / whole,
            "calendar": hour / whole,
        }
    )
    assert found.magnitudes == pytest.approx(
        {"demand_fcst": demand, "price_lag1": price, "calendar": hour}
    )


@pytest.mark.formula(of=model.summary)
def test_the_slope_of_a_series_is_that_of_its_line_per_gw() -> None:
    """A series' slope is what it contributes more for each GW more of it."""
    found = _two_rows().slopes
    assert found == {"demand_fcst": pytest.approx((6 - 2) / (3 - 1))}


@pytest.mark.formula(of=model.summary)
def test_the_strength_of_a_partner_is_its_whole_interaction() -> None:
    """A group's strength with a series is the mean size of its doubled interactions."""
    price = (abs(2 * (1 - 3)) + abs(2 * (-1 - 2))) / 2
    hour = (abs(2 * -1) + abs(2 * 1)) / 2
    assert _two_rows().partners == {
        "demand_fcst": {"price_lag1": price, "calendar": hour}
    }


def _evening() -> Summary:
    """Return what is read of two days, where the price of an hour contributes to each.

    That of the hour k to the hour h, k + 100 h the first day and as much less the
    second.
    """
    from xai_epf.inputs.columns import hour_columns

    hours = np.arange(24.0)
    heat = hours + 100 * hours[:, np.newaxis]
    # The columns from the last hour to the first, so that no place says the hour.
    return _summary(
        hour_columns("price_lag1")[::-1],
        ["price_lag1"] * 24,
        np.concatenate([heat, -heat])[:, ::-1],
    )


@pytest.mark.formula(of=model.summary)
def test_the_own_hour_is_that_of_the_day_before() -> None:
    """The own hour is the mean size of what the price of the same hour contributes."""
    found = _evening().own_hour
    assert found == pytest.approx([hour + 100 * hour for hour in range(24)])


@pytest.mark.formula(of=model.summary)
def test_the_late_evening_is_the_mean_of_the_hours_22_to_24() -> None:
    """The late evening is the mean of what the prices at 21, 22 and 23 contribute."""
    found = _evening().late_evening
    assert found == pytest.approx(
        [(21 + 22 + 23) / 3 + 100 * hour for hour in range(24)]
    )


@pytest.mark.formula(of=model.summary)
def test_a_column_is_selected_at_an_hour_where_any_day_contributes() -> None:
    """A column is selected at an hour where some row of it is not zero."""
    from xai_epf.inputs.columns import DATE

    # Two days: the hour contributes always, and the counter at 5 of the second alone.
    values = np.ones((48, 2))
    values[:, 1] = 0.0
    values[24 + 5, 1] = -0.3
    found = _summary([HOUR, DAY_COUNTER], [CALENDAR, DATE], values)
    assert found.columns == ["hour", "day_counter"]
    assert found.selected is not None
    assert found.selected.tolist() == [[True, hour == 5] for hour in range(24)]


@pytest.mark.formula(of=model.counter_share)
def test_the_share_of_the_counter_is_of_every_column() -> None:
    """The counter's share is its mean absolute contribution over every column's."""
    values = np.array([[1.0, -2.0, 3.0], [-1.0, 4.0, -5.0]])
    columns = np.array(["price_lag1_h00", DAY_COUNTER, HOUR])
    found = model.counter_share(columns, values, DAY_COUNTER)
    assert found == pytest.approx((2 + 4) / ((1 + 1) + (2 + 4) + (3 + 5)))
