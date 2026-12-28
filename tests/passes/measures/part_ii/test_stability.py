"""The tests of how much the models of a seed differ."""

import math

import numpy as np
import pytest

from tests.passes.measures.part_ii.summaries import summary
from tests.passes.measures.told import value
from xai_epf.passes.measures.part_ii import stability
from xai_epf.passes.measures.part_ii.model import Summary

# What each group of two models contributes to two rows: `a`, 1 and 3 by the first and
# 3 and -3 by the second.
_MODELS = [
    summary((0.5, 0.3, 0.2), rows=np.array([[1.0, 0, 0], [3.0, 0, 0]])),
    summary((0.5, 0.3, 0.2), rows=np.array([[3.0, 0, 0], [-3.0, 0, 0]])),
]


def _of_a(models: list[Summary]) -> tuple[float, float]:
    """Return the deviation of `a` among some models, and its magnitude."""
    return stability.stability(models)["a"]


@pytest.mark.formula(of=stability.stability)
def test_a_group_deviates_by_the_mean_of_its_rows_deviations() -> None:
    """A group's deviation is the mean over the rows of that among the models."""
    import statistics

    deviation = (statistics.stdev([1, 3]) + statistics.stdev([3, -3])) / 2
    assert _of_a(_MODELS) == pytest.approx((deviation, (1 + 3 + 3 + 3) / 4))


@pytest.mark.formula(of=stability.stability)
def test_a_single_model_has_no_deviation() -> None:
    """A group of a seed of one model has its magnitude and no deviation."""
    assert _of_a(_MODELS[:1]) == pytest.approx((math.nan, (1 + 3) / 2), nan_ok=True)


@pytest.mark.formula(of=stability.rows)
def test_the_stability_index_is_the_deviation_over_the_consensus() -> None:
    """The index is the mean deviation of the seeds over their mean magnitude."""
    # The last seed has a single model: it counts in the consensus alone.
    found = {0: {"a": (0.1, 1.0)}, 1: {"a": (0.5, 2.0)}, 2: {"a": (math.nan, 6.0)}}
    rows = stability.rows("dnn", found, "EUR/MWh")
    consensus = (1 + 2 + 6) / 3
    assert value(rows, "consensus_importance", subject="a") == consensus
    index = value(rows, "stability_index", subject="a")
    assert index == pytest.approx(((0.1 + 0.5) / 2) / consensus)


@pytest.mark.formula(of=stability.rows)
def test_a_group_no_model_reads_has_no_stability_index() -> None:
    """A group of no importance, or of no deviation, has no index."""
    found = {0: {"unread": (0.0, 0.0), "alone": (math.nan, 1.0)}}
    rows = stability.rows("dnn", found, "EUR/MWh")
    assert math.isnan(value(rows, "stability_index", subject="unread"))
    assert math.isnan(value(rows, "stability_index", subject="alone"))
