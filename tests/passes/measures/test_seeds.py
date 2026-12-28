"""The tests of how a measure is told over the seeds."""

import pytest

from tests.passes.measures.told import value
from xai_epf.passes.measures import seeds


@pytest.mark.formula(of=seeds.over_seeds)
def test_a_measure_is_told_by_its_mean_and_its_sample_deviation() -> None:
    """Over the seeds a measure is its mean, and its deviation over one seed fewer."""
    import statistics

    rows = seeds.over_seeds("mae", "dnn", [1.0, 2.0, 6.0], "EUR/MWh")
    found = [value(rows, name, family="dnn") for name in ("mae_mean", "mae_std")]
    assert found == pytest.approx([(1 + 2 + 6) / 3, statistics.stdev([1, 2, 6])])


@pytest.mark.formula(of=seeds.over_seeds)
def test_a_single_seed_has_no_deviation() -> None:
    """The deviation of a single seed is not a number, and its mean is its value."""
    import math

    rows = seeds.over_seeds("mae", "dnn", [2.5], "EUR/MWh")
    assert value(rows, "mae_mean") == 2.5
    assert math.isnan(value(rows, "mae_std"))
