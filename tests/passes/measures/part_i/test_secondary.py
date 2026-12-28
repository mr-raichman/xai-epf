"""The tests of how far a family is above the best."""

import pytest

from xai_epf.passes.measures.part_i import secondary


@pytest.mark.formula(of=secondary.rows)
def test_a_family_is_above_the_best_mae_of_its_seed_by_a_share() -> None:
    """The deviation from the best is the MAE over its seed's lowest, less 1."""
    from tests.passes.measures.part_i.forecasts import forecast, rising
    from tests.passes.measures.told import value, values

    # The MAE at each seed: 2 and 3 of the tree, 1 and 4 of the copy, and 0.5 of the
    # probe, which is not among those compared and may stand below the best.
    maes = {
        "lightgbm": (2.0, 3.0),
        "naive_previous_day": (-1.0, 4.0),
        "date_probe": (0.5, 0.5),
    }
    days = ["2019-01-01", "2019-01-02"]
    forecasts = {
        family: {
            seed: forecast(days, rising([10, 20]), error)
            for seed, error in enumerate(errors)
        }
        for family, errors in maes.items()
    }
    rows = secondary.rows(forecasts, None, (), (), ["lightgbm", "naive_previous_day"])
    tree = values(rows, "deviation_from_best", family="lightgbm")
    assert tree == pytest.approx([2 / 1 - 1, 3 / 3 - 1])
    probe = values(rows, "deviation_from_best", family="date_probe")
    assert probe == pytest.approx([0.5 / 1 - 1, 0.5 / 3 - 1])
    mean = value(rows, "deviation_from_best_mean", family="lightgbm")
    assert mean == pytest.approx(((2 / 1 - 1) + (3 / 3 - 1)) / 2)
