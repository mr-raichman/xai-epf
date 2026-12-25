import pandas as pd

from xai_epf.run.shared.partition.split import _deal, split
from xai_epf.parameters import DEVELOPMENT, SEEDS, SHARES
from xai_epf.shared.information_sets.resolved_set import resolved

ONE_DAY = pd.Timedelta(days=1)

# The weeks that the current input deletes from the period, the first, which lacks the
# forecasts of the day before, and that of the blackout; and the current gap.
BLACKOUT_WEEK = tuple(pd.date_range("2025-04-29", "2025-05-05", freq="D").date)
DELETED = (
    tuple(pd.date_range("2019-01-01", "2019-01-07", freq="D").date) + BLACKOUT_WEEK
)
GAP = resolved("WITH_PRICE").gap


def test_each_part_is_dealt_its_count_of_weeks():
    # 402 weeks: the validation and the test rounded, and the training the rest.
    for seed in SEEDS:
        _, dealt = _deal(seed, DEVELOPMENT, DELETED, SHARES)
        assert [len(weeks) for weeks in dealt] == [193, 129, 80]


def test_the_held_out_parts_are_whole_weeks_in_their_shares():
    for seed in SEEDS:
        parts = split(seed, DEVELOPMENT, DELETED, GAP)
        assert (len(parts.validation), len(parts.test)) == (129 * 7, 80 * 7)
        for days in (parts.validation, parts.test):
            # A week goes from Tuesday to Monday: each held-out Tuesday carries the six
            # following days to the same part.
            tuesdays = days[days.dayofweek == 1]
            assert len(days) == 7 * len(tuesdays)
            assert all(
                day + offset * ONE_DAY in days
                for day in tuesdays
                for offset in range(7)
            )


def test_no_day_is_in_two_parts_and_only_a_day_beside_a_held_out_week_is_in_none():
    every_day = pd.date_range(*DEVELOPMENT, freq="D")
    gone = pd.DatetimeIndex(DELETED)
    for seed in SEEDS:
        parts = split(seed, DEVELOPMENT, DELETED, GAP)
        held_out = parts.validation.union(parts.test)
        assert parts.validation.intersection(parts.test).empty
        assert parts.training.intersection(held_out).empty
        for day in every_day.difference(parts.training.union(held_out)).difference(
            gone
        ):
            assert day - ONE_DAY in held_out or day + ONE_DAY in held_out


def test_the_deleted_week_is_in_no_part_and_the_days_beside_it_are_dealt_as_any_other():
    """The deleted week does not count as held out.

    If it did, the Monday before and the Tuesday after, which share a week with their
    other neighbours, would leave the training with no held-out week beside them.
    """
    blackout = pd.DatetimeIndex(BLACKOUT_WEEK)
    for seed in SEEDS:
        parts = split(seed, DEVELOPMENT, DELETED, GAP)
        every_part = parts.training.union(parts.validation).union(parts.test)
        assert every_part.intersection(pd.DatetimeIndex(DELETED)).empty
        assert {blackout[0] - ONE_DAY, blackout[-1] + ONE_DAY} <= set(every_part)


def test_no_training_day_is_next_to_a_held_out_day():
    for seed in SEEDS:
        parts = split(seed, DEVELOPMENT, DELETED, GAP)
        held_out = parts.validation.union(parts.test)
        assert not parts.training.shift(1, freq="D").isin(held_out).any()
        assert not parts.training.shift(-1, freq="D").isin(held_out).any()


def test_the_same_seed_gives_the_same_split_and_another_seed_another():
    first, again, other = (split(seed, DEVELOPMENT, DELETED, GAP) for seed in (0, 0, 1))
    assert all(a.equals(b) for a, b in zip(first, again, strict=True))
    assert not first.test.equals(other.test)


def test_a_seeds_deal_changes_with_PROJECT_SEED(monkeypatch):
    """The partition was shuffled with the seed alone, alike with any `PROJECT_SEED`."""
    import numpy as np

    from xai_epf import parameters

    first, again = (_deal(0, DEVELOPMENT, DELETED, SHARES)[1] for _ in range(2))
    monkeypatch.setattr(parameters, "PROJECT_SEED", 1)
    _, other = _deal(0, DEVELOPMENT, DELETED, SHARES)
    assert all(np.array_equal(a, b) for a, b in zip(first, again, strict=True))
    assert not np.array_equal(first[0], other[0])


def test_the_last_days_that_make_no_whole_week_are_deleted_and_in_no_part():
    """The calendar weeks left a first one of six days and a last one of one."""
    import datetime

    from xai_epf.run.deletion_reasons import NO_WHOLE_WEEK
    from xai_epf.run.matrix import _deleted

    # From Tuesday 2019-01-01 to Sunday 2024-09-29: the six days of the last one are
    # left over.
    period = (datetime.date(2019, 1, 1), datetime.date(2024, 9, 29))
    whole = (period[0], datetime.date(2024, 9, 23))
    assert _deleted(period, {}) == {
        day: NO_WHOLE_WEEK for day in pd.date_range("2024-09-24", period[1]).date
    }
    for seed in (0, 1):
        assert all(
            a.equals(b)
            for a, b in zip(
                split(seed, period, DELETED, GAP),
                split(seed, whole, DELETED, GAP),
                strict=True,
            )
        )
