"""The tests of the configurations a pass takes of a search."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from xai_epf.passes.protocol.search import record


@pytest.mark.operation(of=record.configurations)
@given(
    scores=st.lists(st.sampled_from([9.5, 9.6, 9.7, 10.0, 12.0])),
    kept=st.integers(0, 4),
    diverged=st.integers(0, 2),
)
def test_the_best_different_configurations_are_kept(
    scores: list[float], kept: int, diverged: int
) -> None:
    """Those kept differ in score, from the best, and none left out is better."""
    from xai_epf.outside.optuna import EndedTrial

    ranked = [
        EndedTrial(number, score, {"numbers": {"trial": number}})
        for number, score in enumerate(sorted(scores))
    ]
    found = record.configurations(len(ranked) + diverged, ranked, kept)
    assert [one.score for one in found] == sorted(set(scores))[:kept]
    assert [one.rank for one in found] == list(range(len(found)))
    for one in found:
        assert one.trial is not None
        assert ranked[one.trial].score == one.score
        assert one.numbers == {"trial": one.trial}
        assert one.trials == len(scores) + diverged
