"""The tests of an indicator's values as days by hours."""

from typing import NamedTuple

import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from xai_epf.dataset.esios import hourly
from xai_epf.dataset.esios.answer import Published

_MARKET = "Europe/Madrid"
# The day before each clock change, and one of no change near.
_STARTS = ("2024-10-26", "2025-03-29", "2024-06-01")
# The hour a clock change repeats or skips.
_CHANGED = 2


def _instants(start: str) -> pd.DatetimeIndex:
    """Return each instant of three days of the market."""
    first = pd.Timestamp(start, tz=_MARKET)
    end = first + pd.DateOffset(days=3)
    return pd.date_range(first, end, freq="h", inclusive="left")


class _Served(NamedTuple):
    """Some days' instants, the values served and those the anchor published.

    Both by the place of their instant.
    """

    instants: pd.DatetimeIndex
    values: dict[int, int]
    anchored: set[int] | None

    def published(self, *again: int) -> list[Published]:
        """Return the values served, the first one again so many minutes later."""
        first = self.instants[min(self.values)]
        served = {self.instants[place]: value for place, value in self.values.items()}
        return [
            Published("Península", at.isoformat(), value)
            for at, value in [
                *served.items(),
                *((first + pd.Timedelta(minutes=late), 1) for late in again),
            ]
        ]

    def anchor(self) -> set[pd.Timestamp] | None:
        if self.anchored is None:
            return None
        return {self.instants[place].tz_convert("UTC") for place in self.anchored}


# Places of three days, whichever they are: the shortest of them have 71 instants.
_PLACES = st.integers(0, 70)


@st.composite
def _served(draw: st.DrawFn) -> _Served:
    """Draw which instants were served, each with a value of its own."""
    return _Served(
        _instants(draw(st.sampled_from(_STARTS))),
        {place: place + 1 for place in draw(st.sets(_PLACES, min_size=1))},
        draw(st.one_of(st.none(), st.sets(_PLACES))),
    )


@pytest.mark.operation(of=hourly.hourly)
@given(served=_served(), minutes=st.sampled_from([0, 15]))
def test_an_hour_is_what_was_served_or_zero_by_the_anchor(
    served: _Served, minutes: int
) -> None:
    """An hour is as served, zero by its anchor or empty, and no value is lost."""
    import numpy as np

    from xai_epf import Refusal

    # One value more, at the same instant or off the hour, would be doubled or lost.
    with pytest.raises(Refusal):
        hourly.hourly(served.published(minutes), served.anchor())
    instants, values, anchored = served
    found = hourly.hourly(served.published(), served.anchor())
    there = values.keys() | (anchored or set())
    days = set(pd.DatetimeIndex(found.index).date)
    assert days == {instants[place].date() for place in there}
    # The hour a clock change repeats or skips is of no instant alone.
    counts = instants.normalize().value_counts()
    for place, instant in enumerate(instants):
        repaired = counts[instant.normalize()] != 24 and instant.hour == _CHANGED
        if instant.date() not in days or repaired:
            continue
        day = found.loc[str(instant.date())].to_numpy(dtype=float)
        if place in there:
            assert day[instant.hour] == values.get(place, 0)
        else:
            assert np.isnan(day[instant.hour])


@pytest.mark.operation(of=hourly._repair_dst)
@given(
    hours=st.sampled_from([23, 24, 25]).flatmap(
        lambda count: st.lists(st.floats(-500, 4000), min_size=count, max_size=count)
    )
)
def test_a_repair_moves_the_changed_hour_alone(hours: list[float]) -> None:
    """A day has 24 hours, the served in order and the repaired between its two."""
    found = hourly._repair_dst(hours)
    assert len(found) == 24
    assert found[:2] == hours[:2]
    assert found[3:] == hours[-21:]
    beside = {23: hours[1:3], 24: hours[2:3], 25: hours[2:4]}[len(hours)]
    assert min(beside) <= found[2] <= max(beside)


@pytest.mark.formula(of=hourly._repair_dst)
def test_the_hour_the_clock_skips_is_the_mean_of_the_two_beside_it() -> None:
    """The hour March skips is the mean of the price before it and that after it."""
    # The first five prices of 2025-03-30, which goes from 01:00 to 03:00.
    found = hourly._repair_dst([3.6, 3.2, 0.65, 0.1, 0.09, *[0.0] * 18])
    assert found[:5] == pytest.approx([3.6, 3.2, (3.2 + 0.65) / 2, 0.65, 0.1])


@pytest.mark.formula(of=hourly._repair_dst)
def test_the_hour_the_clock_repeats_is_the_mean_of_its_two() -> None:
    """The hour October repeats is the mean of its two prices."""
    # The first five prices of 2024-10-27, whose 02:00 comes twice.
    found = hourly._repair_dst([87.71, 83.31, 82.23, 80.68, 81.3, *[0.0] * 20])
    assert found[:4] == pytest.approx([87.71, 83.31, (82.23 + 80.68) / 2, 81.3])
