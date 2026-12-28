"""The tests of how the deleted days are told."""

import datetime as dt
import re
from typing import NamedTuple

import pytest
from hypothesis import given
from hypothesis import strategies as st

from xai_epf.passes.protocol import deleted_days
from xai_epf.passes.split import NO_WHOLE_WEEK, WEEK

_FIRST = dt.date(2019, 1, 1)
_LINE = re.compile(r"(?:from )?(\S+?)(?: to (\S+?))?: (.+)")
# Each reason, by what tells it in a line.
_REASONS = {
    "its week": WEEK,
    "no whole week": NO_WHOLE_WEEK,
    "without price_lag1": ["price_lag1"],
    "without price_lag1, hydro_sched_lag1": ["price_lag1", "hydro_sched_lag1"],
}


class _Stretch(NamedTuple):
    first: dt.date
    last: dt.date
    reason: str

    def days(self) -> dict[dt.date, str]:
        """Return each day of the stretch, with its reason."""
        count = (self.last - self.first).days + 1
        return {
            self.first + dt.timedelta(days=place): self.reason for place in range(count)
        }


def _read(line: str) -> _Stretch:
    match = _LINE.fullmatch(line)
    assert match is not None
    first, last, reason = match.groups()
    return _Stretch(
        dt.date.fromisoformat(first), dt.date.fromisoformat(last or first), reason
    )


@pytest.mark.operation(of=deleted_days.told)
@given(gone=st.dictionaries(st.integers(0, 12), st.sampled_from(list(_REASONS))))
def test_each_deleted_day_is_told_once_with_its_reason(gone: dict[int, str]) -> None:
    """The stretches told have each deleted day once, in order, with its own reason."""
    import itertools

    days = {_FIRST + dt.timedelta(days=place): gone[place] for place in sorted(gone)}
    lines = deleted_days.told({day: _REASONS[said] for day, said in days.items()})
    assert [line.split()[0] for line in lines[:1]] == [str(len(days))] * bool(days)
    stretches = [_read(line) for line in lines[1:]]
    told = [day for stretch in stretches for day in stretch.days().items()]
    assert told == list(days.items())
    # Two stretches that follow one another with one reason are one.
    for one, other in itertools.pairwise(stretches):
        assert one.reason != other.reason or (other.first - one.last).days > 1
