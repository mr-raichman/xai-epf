import numpy as np
import pandas as pd
import pytest

from xai_epf import Refusal
from xai_epf.run.shared.record import save_model
from xai_epf.run.shared.partition.split import _Split
from xai_epf.shared.calendar.hours_per_day import HOURS_PER_DAY
from xai_epf.run.shared.additivity.additivity_tolerance import TOLERANCE
from xai_epf.run.shared.fitted_model import Fitted
from xai_epf.run import attribution as tree

# Three test days, of which the first two are explained.
TEST_DAYS = pd.date_range("2019-01-01", periods=3, freq="D")
EXPLAINED = TEST_DAYS[:2]


def _saved(
    tmp_path, arrays, predicted, stored, explained=EXPLAINED, gap=0.0, margin=TOLERANCE
):
    """Save a fitted model with `arrays` and `predicted`, and return its path.

    `gap` is the residual of the explanation that the fit says, and `margin` its margin.
    """
    none = TEST_DAYS[:0]
    path = tmp_path / "seed_0_0.npz"
    # An actual price that varies, so that the R² comes out of it.
    actual = np.arange(len(predicted), dtype=float)
    fitted = Fitted(predicted, actual, arrays, gap, margin, stored=stored)
    save_model(path, _Split(none, none, TEST_DAYS), explained, fitted, 0)
    return path


def _tree(values):
    """Return the test prediction that `values` make with a base of 50.

    On the days that are not explained it is zero.
    """
    return np.concatenate([50.0 + values.sum(axis=1), np.zeros(HOURS_PER_DAY)])


def test_a_file_off_only_by_float32_rounding_takes_its_name(tmp_path):
    # Values large enough that saving them as `float32` goes past the margin by itself.
    values = np.random.default_rng(0).normal(0, 1e5, (2 * HOURS_PER_DAY, 200))
    rounded = values.astype(np.float32).astype(np.float64)
    assert (
        np.abs(50.0 + rounded.sum(axis=1) - _tree(values)[: 2 * HOURS_PER_DAY]).max()
        > TOLERANCE
    )
    path = _saved(
        tmp_path,
        {"values": values, "base": 50.0},
        _tree(values),
        lambda found: tree._sums(found, with_interactions=False),
    )
    assert path.exists()


def test_a_fit_whose_explanation_misses_its_margin_is_refused_before_any_file(
    tmp_path,
):
    """Like the fit of a network that strayed 0.0011 from it, with margin 0.001."""
    values = np.zeros((2 * HOURS_PER_DAY, 3))
    with pytest.raises(
        Refusal, match="it strays 0.0011 from it, more than the margin of 0.001$"
    ):
        _saved(
            tmp_path,
            {"values": values, "base": 50.0},
            _tree(values),
            lambda found: tree._sums(found, with_interactions=False),
            gap=0.0011,
            margin=0.001,
        )
    assert not list(tmp_path.iterdir())


def test_a_file_that_does_not_add_up_is_refused_and_takes_no_name(tmp_path):
    """A file not summing what it explains would make figures of another explanation."""
    # The predictions saved in another order, as a badly written file would leave them.
    values = np.random.default_rng(0).normal(0, 10, (2 * HOURS_PER_DAY, 20))
    with pytest.raises(Refusal):
        _saved(
            tmp_path,
            {"values": values, "base": 50.0},
            _tree(values)[::-1],
            lambda found: tree._sums(found, with_interactions=False),
        )
    assert not (tmp_path / "seed_0_0.npz").exists()


def test_a_file_holding_a_nan_is_refused(tmp_path):
    # A network that diverges gives NaN.
    values = np.random.default_rng(0).normal(0, 10, (2 * HOURS_PER_DAY, 20))
    predicted = _tree(values)
    values[0, 0] = np.nan
    with pytest.raises(Refusal):
        _saved(
            tmp_path,
            {"values": values, "base": 50.0},
            predicted,
            lambda found: tree._sums(found, with_interactions=False),
        )


def test_explained_days_other_than_the_first_test_days_fail(tmp_path):
    # With other explained days, the reading would compare the sums with the predictions
    # of other days, and here, where all are worth the same, it would not notice.
    values = np.zeros((2 * HOURS_PER_DAY, 3))
    with pytest.raises(ValueError) as raised:
        _saved(
            tmp_path,
            {"values": values, "base": 50.0},
            np.full(3 * HOURS_PER_DAY, 50.0),
            lambda found: tree._sums(found, with_interactions=False),
            TEST_DAYS[1:],
        )
    assert not isinstance(raised.value, Refusal)


def test_each_explained_familys_sums_read_its_own_arrays(tmp_path):
    from xai_epf.run import dnn_train as network, elastic_net_train as net

    rng = np.random.default_rng(0)
    # The tree at its best configuration: each row of interactions sums the contribution
    # of its column, here put on the diagonal.
    values = rng.normal(0, 10, (2 * HOURS_PER_DAY, 4))
    sample = np.array([1, 5, 30])
    interactions = np.zeros((len(sample), 4, 4))
    interactions[:, np.arange(4), np.arange(4)] = values[sample]
    assert _saved(
        tmp_path,
        {
            "values": values,
            "base": 50.0,
            "interaction_rows": sample,
            "interactions": interactions,
        },
        _tree(values),
        lambda found: tree._sums(found, with_interactions=True),
    ).exists()
    # The neural network: contributions per day, column and hour, and the prediction of
    # all the test days.
    values = rng.normal(0, 10, (2, 5, HOURS_PER_DAY))
    base = rng.normal(0, 10, HOURS_PER_DAY)
    predicted = np.concatenate(
        [(base + values.sum(axis=1)).ravel(), np.zeros(HOURS_PER_DAY)]
    )
    assert _saved(
        tmp_path, {"values": values, "base": base}, predicted, network._sums
    ).exists()
    # The elastic net, in the transformed space.
    values = rng.normal(0, 1, (2 * HOURS_PER_DAY, 6))
    base = rng.normal(0, 1, 2 * HOURS_PER_DAY)
    assert _saved(
        tmp_path,
        {"values": values, "base": base, "transformed": base + values.sum(axis=1)},
        np.zeros(3 * HOURS_PER_DAY),
        net._sums,
    ).exists()


def test_a_file_with_a_reference_adds_up_once_the_reference_is_taken_away(tmp_path):
    """The file saves the prediction in price.

    It explains the distance to the reference.
    """
    import types

    from xai_epf.run.shared.priced import priced

    values = np.random.default_rng(0).normal(0, 10, (2 * HOURS_PER_DAY, 20))
    built = types.SimpleNamespace(
        reference=pd.Series([60.0, 70.0, 80.0], index=TEST_DAYS),
        actual=pd.DataFrame(
            np.arange(3 * HOURS_PER_DAY, dtype=float).reshape(3, -1), index=TEST_DAYS
        ),
    )
    none = TEST_DAYS[:0]
    fitted = Fitted(
        _tree(values),
        np.zeros(3 * HOURS_PER_DAY),
        {"values": values, "base": 50.0},
        0.0,
        TOLERANCE,
        stored=lambda found: tree._sums(found, with_interactions=False),
    )
    with_reference = priced(fitted, built, TEST_DAYS)
    path = tmp_path / "seed_0_0.npz"
    save_model(path, _Split(none, none, TEST_DAYS), EXPLAINED, with_reference, 0)
    assert path.exists()
    # The same prediction in price, without the saved reference, would not sum.
    lost = with_reference._replace(arrays={"values": values, "base": 50.0})
    with pytest.raises(
        Refusal, match="saved explanation of the configuration 0 does not return"
    ):
        save_model(
            tmp_path / "seed_0_1.npz", _Split(none, none, TEST_DAYS), EXPLAINED, lost, 0
        )


def test_a_column_s_group_is_its_series_at_its_lag_and_no_other():
    """The day-before demand began with the name of the day's, and entered its group."""
    from xai_epf.shared.information_sets import information, resolved_set
    from xai_epf.shared.groups.seriesless_groups import CALENDAR
    from xai_epf.shared.groups.column_group import group

    with_price = resolved_set.resolved("WITH_PRICE")
    assert group("demand_fcst_lag1_h05", with_price) == "demand_fcst_lag1"
    assert group("demand_fcst_lag1", with_price) == "demand_fcst_lag1"
    assert group("demand_fcst_h05", with_price) == "demand_fcst"
    assert group("price_lag1_h23", with_price) == "price_lag1"
    assert group("day_of_week_3", with_price) == CALENDAR
    # A series that begins with the name of the price entered the group of the price.
    other = information._Resolved(
        "OTHER", {information.PRICE: [1], "price_spread": [0]}, None, 1
    )
    assert group("price_spread_h03", other) == "price_spread"
