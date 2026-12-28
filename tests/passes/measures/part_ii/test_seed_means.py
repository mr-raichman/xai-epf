"""The tests of what a seed says by its models."""

import pytest

from tests.passes.measures.part_ii.summaries import summary
from xai_epf.passes.measures.part_ii import seed_means


@pytest.mark.formula(of=seed_means.means)
def test_the_share_of_a_seed_is_the_mean_of_its_models() -> None:
    """A group's share at a seed is the mean of its models with some contribution."""
    models = {
        (0, 0): summary((0.6, 0.3, 0.1)),
        (0, 1): None,
        (0, 2): summary((0.2, 0.3, 0.5)),
        (1, 0): summary((0.7, 0.2, 0.1)),
        (2, 0): None,
    }
    shares, _ = seed_means.means(seed_means.by_seed(models))
    assert shares["a"] == {0: pytest.approx((0.6 + 0.2) / 2), 1: 0.7}


@pytest.mark.formula(of=seed_means.means)
def test_the_slope_of_a_seed_is_the_mean_of_its_models() -> None:
    """A series' slope at a seed is the mean of its models with some contribution."""
    models = {
        0: [summary((0.5, 0.5, 0), (2.0, 1.0)), summary((0.5, 0.5, 0), (5.0, 1.0))]
    }
    _, slopes = seed_means.means(models)
    assert slopes["b"] == {0: (2 + 5) / 2}
