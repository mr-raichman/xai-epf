"""The tests of the main measures of the explanations."""

from typing import TYPE_CHECKING

import pytest

from tests.passes.measures.part_ii.summaries import summary
from tests.passes.measures.told import value
from xai_epf.passes.measures.part_ii import main
from xai_epf.passes.measures.table import Row

if TYPE_CHECKING:
    from xai_epf.passes.measures.part_ii.model import Summary

_FAMILY = "elastic_net"


def _rows(*slopes: float) -> list[Row]:
    """Return the measures of four seeds, the last without any contribution.

    The slopes are those of `b` at the others.
    """
    models: dict[tuple[int, int], Summary | None] = {
        (seed, 0): summary((0.5, 0.3, 0.2), (slope, 0.0))
        for seed, slope in enumerate(slopes)
    }
    return main.rows({_FAMILY: models | {(3, 0): None}})


@pytest.mark.formula(of=main.rows)
def test_the_sign_of_a_slope_is_that_of_its_mean() -> None:
    """A slope has the sign of the seeds' mean, against it each seed of another one."""
    # The mean of 5, -1 and -1 is positive: against it two seeds, and that without any.
    rows = _rows(5.0, -1.0, -1.0)
    assert value(rows, "slope_mean", subject="b") == (5 - 1 - 1) / 3
    assert value(rows, "sign", subject="b") == (5 - 1 - 1) / abs(5 - 1 - 1)
    assert value(rows, "sign_against", subject="b") == 1 + 1 + 1
    falling = _rows(1.0, -4.0, -3.0)
    assert value(falling, "sign", subject="b") == (1 - 4 - 3) / abs(1 - 4 - 3)
    assert value(falling, "sign_against", subject="b") == 1 + 1


@pytest.mark.formula(of=main.rows)
def test_a_slope_of_no_sign_has_every_seed_against_it() -> None:
    """A slope whose mean is 0 has no sign, and every seed goes against it."""
    rows = _rows(1.0, 1.0, -2.0)
    assert value(rows, "sign", subject="b") == 1 + 1 - 2
    assert value(rows, "sign_against", subject="b") == 3 + 1


def _ordered(*shares: tuple[float, float]) -> list[Row]:
    """Return the measures of the shares of `a` and `b` at each seed."""
    return main.rows(
        {
            _FAMILY: {
                (seed, 0): summary((one, other, 0.0))
                for seed, (one, other) in enumerate(shares)
            }
            | {(9, 0): None}
        }
    )


@pytest.mark.formula(of=main.rows)
def test_the_seeds_against_an_order_do_not_show_it() -> None:
    """Against the order of two groups are the seeds of another, tied or without any."""
    # The first above by its mean: a seed ties and another is the other way.
    shares = [(0.9, 0.1), (0.8, 0.2), (0.5, 0.5), (0.4, 0.6)]
    found = value(_ordered(*shares), "order_against", subject="a", other_subject="b")
    assert found == 1 + 1 + 1


@pytest.mark.formula(of=main.rows)
def test_an_order_is_told_from_the_group_above() -> None:
    """Of two groups the order is told of the one above, second though it stands."""
    from tests.passes.measures.told import values

    shares = [(0.1, 0.9), (0.2, 0.8), (0.6, 0.4)]
    rows = _ordered(*shares)
    assert value(rows, "order_against", subject="b", other_subject="a") == 1 + 1
    assert values(rows, "order_against", subject="a", other_subject="b") == []


@pytest.mark.formula(of=main.rows)
def test_two_groups_tied_have_every_seed_against_their_order() -> None:
    """Two groups of one mean have no order, and every seed goes against it."""
    rows = _ordered((0.75, 0.25), (0.25, 0.75))
    assert value(rows, "order_against", subject="a", other_subject="b") == 2 + 1


# The strength of each group with a series at two seeds: the three strongest are g1, g3
# and g2 at the first, and g2, g4 and g1 at the second.
_FIRST = {"g1": 3.0, "g2": 1.0, "g3": 2.0, "g4": 0.5}
_SECOND = {"g1": 1.0, "g2": 4.0, "g3": 0.2, "g4": 3.0}


def _partner(measure: str, group: str) -> float:
    """Return a measure of a group as a partner of `b`, over the two seeds."""
    said = summary((0.5, 0.3, 0.2))
    rows = main.rows(
        {
            "lightgbm": {
                (0, 0): said._replace(partners={"b": _FIRST}),
                # A second configuration has no interactions.
                (0, 1): said,
                (1, 0): said._replace(partners={"b": _SECOND}),
            }
        }
    )
    return value(rows, measure, subject="b", other_subject=group)


@pytest.mark.formula(of=main.rows)
def test_the_strength_of_a_partner_is_its_mean_over_the_seeds() -> None:
    """A group's strength with a series is the mean of the seeds' best models."""
    assert _partner("partner_strength_mean", "g1") == (3 + 1) / 2


@pytest.mark.formula(of=main.rows)
def test_a_partner_counts_at_the_seeds_where_it_is_of_the_three_strongest() -> None:
    """A partner's seeds are those where it is among the three strongest."""
    found = {group: _partner("partner_seeds", group) for group in _FIRST}
    assert found == {"g1": 1 + 1, "g2": 1 + 1, "g3": 1 + 0, "g4": 0 + 1}


@pytest.mark.formula(of=main.rows)
def test_the_selection_is_the_share_of_the_models_that_select_a_column() -> None:
    """A column's selection is the share of the models that select it at each hour."""
    import numpy as np

    # Of three models, the first and the second select `y` at 5, and the third at 5 and
    # at 6; none at any other hour.
    at_5, at_both = (
        np.isin(np.arange(24), hours)[:, np.newaxis] for hours in ([5], [5, 6])
    )
    said = summary((0.5, 0.3, 0.2))
    one = said._replace(columns=["y"], selected=at_5)
    models: dict[tuple[int, int], Summary | None] = {
        (0, 0): one,
        (0, 1): one,
        (1, 0): one._replace(selected=at_both),
        (2, 0): None,
    }
    rows = main.rows({_FAMILY: models})
    by_hour = [value(rows, "selection", subject="y", hour=hour) for hour in (4, 5, 6)]
    assert by_hour == pytest.approx([0 / 3, 3 / 3, 1 / 3])
    whole = value(rows, "selection", subject="y", hour=None)
    assert whole == pytest.approx((3 / 3 + 1 / 3) / 24)
