"""The tests of the rMAE of each fitted model and of each family."""

import pytest

from tests.passes.measures.told import value
from xai_epf.passes.measures.part_i import main

_COPY = "naive_previous_week"


def _scored(mae: float) -> dict[str, float]:
    return {"r2": 0.5, "mae": mae}


# The tree at two seeds, two configurations of the first; and the copy.
_SCORES = {
    "lightgbm": {(0, 0): _scored(10.0), (0, 1): _scored(12.0), (1, 0): _scored(9.0)},
    _COPY: {(0, 0): _scored(20.0), (1, 0): _scored(18.0)},
}


@pytest.mark.formula(of=main.rows)
def test_the_rmae_is_the_mae_over_the_copy_s_at_the_same_seed() -> None:
    """A model's rMAE is its MAE over that of the copy at its own seed."""
    rows = main.rows(_SCORES, _COPY, ["lightgbm"])
    found = [
        value(rows, "rmae", family="lightgbm", seed=seed, rank=rank)
        for seed, rank in _SCORES["lightgbm"]
    ]
    assert found == [10 / 20, 12 / 20, 9 / 18]


@pytest.mark.formula(of=main.rows)
def test_a_family_is_told_by_the_best_configuration_of_each_seed() -> None:
    """A family's mean is over the best configuration of each seed, and no other."""
    rows = main.rows(_SCORES, _COPY, ["lightgbm"])
    assert value(rows, "mae_mean", family="lightgbm") == (10 + 9) / 2
    assert value(rows, "rmae_mean", family="lightgbm") == (10 / 20 + 9 / 18) / 2
