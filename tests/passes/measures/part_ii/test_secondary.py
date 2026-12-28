"""The tests of how alike the models, the seeds and the families are."""

import statistics

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from tests.passes.measures.part_ii.summaries import summary
from tests.passes.measures.told import value
from xai_epf.passes.measures.part_ii import secondary
from xai_epf.passes.measures.part_ii.model import Summary
from xai_epf.passes.measures.table import Row

type _Models = dict[tuple[int, int], Summary | None]

# The shares, the slopes and the magnitudes of `a`, `b` and `c` of three models, two of
# the first seed, and one of the second that says nothing.
_MODELS: _Models = {
    (0, 0): summary((0.6, 0.3, 0.1), (1.0, 2.0), (1.0, 2.0, 0.1)),
    (0, 1): summary((0.4, 0.5, 0.1), (3.0, 2.0), (2.0, 1.0, 0.1)),
    (1, 0): summary((0.7, 0.2, 0.1), (5.0, 2.0), (3.0, 1.0, 0.1)),
    (1, 1): None,
}
_STABILITIES = {0: dict.fromkeys("abc", (0.1, 1.0))}


def _rows(models: _Models) -> list[Row]:
    said = [one for one in models.values() if one]
    return secondary.rows(
        {"dnn": models},
        {"dnn": _STABILITIES},
        {},
        {"dnn": secondary.spearman_pairs(said)},
    )


def _told(
    models: _Models, measure: str, group: str | None = None, other: str | None = None
) -> float:
    """Return a measure of some models, of a group or of two where it is of any."""
    return value(_rows(models), measure, subject=group, other_subject=other)


@pytest.mark.formula(of=secondary.rows)
def test_the_models_are_as_alike_as_the_mean_of_their_pairs() -> None:
    """The mean Spearman of a family is over each pair of its models once."""
    # The ranks are 3, 2 and 1; 2, 3 and 1; and 3, 2 and 1 again.
    apart = statistics.correlation([3, 2, 1], [2, 3, 1])
    found = _told(_MODELS, "spearman_mean")
    assert found == pytest.approx((apart + 1 + apart) / 3)


@pytest.mark.formula(of=secondary.rows)
def test_the_flip_rate_is_the_share_of_the_models_against_the_mean() -> None:
    """The flip rate is the share of the models of another order than the mean's."""
    # The magnitudes of `a` less those of `b` are -1, 1 and 2, of positive mean, and
    # those of `a` less those of `c` positive every one.
    found = [_told(_MODELS, "flip_rate", "a", other) for other in "bc"]
    assert found == pytest.approx([1 / 3, 0 / 3])


@pytest.mark.formula(of=secondary.rows)
def test_a_tie_is_a_flip() -> None:
    """A model where two groups tie counts against their order."""
    tied = {
        (0, 0): _MODELS[0, 0],
        (0, 1): summary((0.6, 0.3, 0.1), magnitudes=(2, 2, 1)),
    }
    assert _told(tied, "flip_rate", "a", "b") == (0 + 1) / 2


@pytest.mark.formula(of=secondary.rows)
def test_what_is_between_the_seeds_is_a_share_of_the_squares() -> None:
    """Between the seeds is the share of the squares that their means leave."""
    # The slopes of `b` are 1 and 3 at the first seed, and 5 at the second.
    means = [(1 + 3) / 2, (1 + 3) / 2, 5]
    share = statistics.pvariance(means) / statistics.pvariance([1, 3, 5])
    assert _told(_MODELS, "between_seeds_slope", "b") == pytest.approx(share)


@pytest.mark.formula(of=secondary.rows)
def test_values_all_equal_have_nothing_between_the_seeds() -> None:
    """What every model says alike has no dispersion to part between the seeds."""
    import math

    assert math.isnan(_told(_MODELS, "between_seeds_slope", "c"))


@pytest.mark.formula(of=secondary.rows)
def test_an_hour_is_told_by_the_mean_of_the_seeds() -> None:
    """What the models say of an hour is averaged by seed, and then over the seeds."""
    said = summary((0.6, 0.3, 0.1))
    models: _Models = {
        key: said._replace(own_hour=np.arange(24.0) + at_0, late_evening=np.zeros(24))
        for key, at_0 in (((0, 0), 1.0), ((0, 1), 3.0), ((1, 0), 8.0))
    }
    rows = _rows(models)
    first = (1 + 3) / 2 + 5
    assert value(rows, "own_hour", hour=5, seed=0) == first
    assert value(rows, "own_hour", hour=5, seed=None) == (first + (8 + 5)) / 2


@pytest.mark.formula(of=secondary._agreements)
def test_two_families_agree_by_their_ranks_pairs_tops_and_signs() -> None:
    """The five agreements are of the ranks, the pairs, the top three and the signs."""
    # Of four groups, the first ranks them 1, 2, 3 and 4, and the second 3, 2, 4 and 1:
    # among the pairs, only the third is below the first and the second in both. The
    # top three share the first two, and only the second at its place.
    first = np.array([0.4, 0.3, 0.2, 0.1]), np.array([1.0, -1.0, 2.0])
    second = np.array([0.2, 0.3, 0.1, 0.4]), np.array([3.0, 1.0, 1.0])
    found = secondary._agreements(first, second)
    assert found == pytest.approx(
        {
            "rank_correlation": statistics.correlation([1, 2, 3, 4], [3, 2, 4, 1]),
            "pairwise_rank_agreement": (1 + 1) / (4 * 3 / 2),
            "feature_agreement": (1 + 1) / 3,
            "rank_agreement": 1 / 3,
            "sign_agreement": (1 + 1) / 3,
        }
    )


# The shares of three groups, not all alike: those would have no ranks.
_SHARES = st.tuples(*[st.integers(0, 4)] * 3).filter(lambda drawn: len(set(drawn)) > 1)
_SLOPES = st.tuples(*[st.integers(-1, 1)] * 2)
_AGREEMENTS = (
    "rank_correlation",
    "pairwise_rank_agreement",
    "feature_agreement",
    "rank_agreement",
    "sign_agreement",
)


@pytest.mark.operation(of=secondary._between_families)
@given(
    one=st.tuples(_SHARES, _SLOPES),
    other=st.tuples(_SHARES, _SLOPES),
    groups=st.permutations("abc"),
    series=st.permutations("bc"),
)
def test_no_agreement_reads_the_order_a_family_lists_its_groups_in(
    one: tuple[tuple[int, ...], tuple[int, ...]],
    other: tuple[tuple[int, ...], tuple[int, ...]],
    groups: list[str],
    series: list[str],
) -> None:
    """Two families agree the same whatever order one of them has its groups in."""
    first, second = (summary(shares, slopes) for shares, slopes in (one, other))
    turned = second._replace(
        shares={name: second.shares[name] for name in groups},
        slopes={name: second.slopes[name] for name in series},
    )
    found, again = (
        [
            value(rows, name, family="dnn", other_family="lightgbm")
            for name in _AGREEMENTS
        ]
        for said in (second, turned)
        for rows in [
            secondary._between_families({"dnn": {0: [first]}, "lightgbm": {0: [said]}})
        ]
    )
    assert again == pytest.approx(found)


@pytest.mark.operation(of=secondary.spearman_pairs)
@given(shares=st.lists(_SHARES, max_size=5))
def test_two_models_are_as_alike_among_others_as_alone(
    shares: list[tuple[int, ...]],
) -> None:
    """Each pair of models has one correlation, that it would have by itself."""
    import itertools

    models = [summary(one) for one in shares]
    alone = [
        secondary.spearman_pairs(list(pair)).item()
        for pair in itertools.combinations(models, 2)
    ]
    assert secondary.spearman_pairs(models).tolist() == pytest.approx(alone)
    for (one, other), found in zip(
        itertools.combinations(shares, 2), alone, strict=True
    ):
        assert -1 - 1e-9 <= found <= 1 + 1e-9
        assert found == pytest.approx(1) or one != other
