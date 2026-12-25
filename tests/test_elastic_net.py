import numpy as np
import pytest

from xai_epf import Refusal
from xai_epf.shared.calendar.calendar_columns import HOUR
from xai_epf.run.regression import (
    _by_hour,
    _prepared,
    _Scaler,
    attribute_rows,
    fit_rows,
)

PENALTY, MIXING = 0.01, 0.5

# Hours at which the solar forecast is zero every day, and the evening hour at which
# it is zero more than half of the days: the two forms it takes in the real data.
NIGHT, EVENING = (0, 1, 2, 3, 4, 5, 23), 20


def per_hour_table(days=120, seed=0):
    """Return the hourly matrix of some synthetic series."""
    import pandas as pd

    from xai_epf.run.matrix import matrices
    from xai_epf.shared.information_sets.information import PRICE
    from xai_epf.shared.information_sets.resolved_set import resolved

    rng = np.random.default_rng(seed)
    index = pd.date_range("2021-01-01", periods=days, freq="D", name="day")

    def frame(values):
        from xai_epf.shared.calendar.hour_columns import HOUR_COLUMNS

        return pd.DataFrame(values, index=index, columns=HOUR_COLUMNS)

    solar = rng.uniform(0, 8000, (days, 24))
    solar[:, NIGHT] = 0.0
    solar[:, EVENING] = np.where(rng.random(days) < 0.6, 0.0, solar[:, EVENING])
    series = {
        "demand_fcst": frame(rng.uniform(20000, 40000, (days, 24))),
        "wind_fcst": frame(rng.uniform(500, 15000, (days, 24))),
        "solar_fcst": frame(solar),
        PRICE: frame(rng.uniform(-2, 200, (days, 24))),
        "nuclear_sched": frame(rng.uniform(4000, 7000, (days, 24))),
        "gas_sched": frame(rng.uniform(1000, 12000, (days, 24))),
        "coal_sched": frame(rng.uniform(0, 3000, (days, 24))),
        "hydro_sched": frame(rng.uniform(1000, 10000, (days, 24))),
    }
    return matrices(series, resolved("WITH_PRICE")).hourly


def test_each_hours_model_reads_only_the_rows_of_its_hour():
    X, y = per_hour_table()
    before = fit_rows(X, y, PENALTY, MIXING)
    changed = y.copy()
    changed[(X[HOUR] == 5).to_numpy()] += 40 * np.arange((X[HOUR] == 5).sum()) % 90
    after = fit_rows(X, changed, PENALTY, MIXING)
    for hour in range(24):
        same = np.array_equal(
            before[hour].model.coefficients, after[hour].model.coefficients
        )
        assert same == (hour != 5)


def test_solar_leaves_the_night_hours_and_keeps_its_evening_without_mad():
    X, y = per_hour_table()
    model = fit_rows(X, y, PENALTY, MIXING)
    for hour in NIGHT:
        assert "solar_fcst" not in model[hour].columns
    evening = model[EVENING]
    assert "solar_fcst" in evening.columns
    solar = X.loc[(X[HOUR] == EVENING).to_numpy(), "solar_fcst"].to_numpy()
    assert evening.inputs.scale[evening.columns.index("solar_fcst")] == np.std(solar)
    explained = attribute_rows(model, X)
    night = X[HOUR].isin(NIGHT).to_numpy()
    assert (explained.values.loc[night, "solar_fcst"] == 0).all()


def test_over_the_rows_it_was_fitted_on_each_contribution_averages_zero():
    """The property that makes SHAP values of them, which the sum could not see.

    The centre is the mean of the fitting rows of the hour, and that is why the base is
    the mean prediction of those rows; the sum holds with any centre.
    """
    X, y = per_hour_table()
    model = fit_rows(X, y, PENALTY, MIXING)
    explained = attribute_rows(model, X)
    for hour in range(24):
        rows = (X[HOUR] == hour).to_numpy()
        assert np.allclose(explained.values[rows].mean(), 0, atol=1e-9)
        assert np.isclose(
            explained.base[rows].iloc[0], explained.transformed[rows].mean()
        )


def test_moving_one_column_of_a_row_moves_only_its_own_contribution():
    """A contribution to another column would sum the same, with the same mean.

    The order of the model's matrix, the scaled ones and then the dummies, is not that
    of the hourly matrix.
    """
    X, y = per_hour_table()
    model = fit_rows(X, y, PENALTY, MIXING)
    before = attribute_rows(model, X).values
    shifted = X.copy()
    rows = (shifted[HOUR] == 13).to_numpy()
    shifted.loc[rows, "wind_fcst"] += 1000.0
    moved = attribute_rows(model, shifted).values - before
    assert (moved.loc[rows, "wind_fcst"] != 0).all()
    assert (moved.drop(columns="wind_fcst") == 0).all().all()
    assert (moved.loc[~rows] == 0).all().all()


def test_the_base_and_the_contributions_return_the_rows_own_prediction():
    from xai_epf.run.regression import predict_rows

    # Two independent paths: the contributions come from `coef_` and `intercept_`, the
    # prediction from `predict`, and `sinh` returns the latter to the price the model
    # gives.
    X, y = per_hour_table()
    model = fit_rows(X, y, PENALTY, MIXING)
    explained = attribute_rows(model, X)
    summed = explained.base + explained.values.sum(axis="columns")
    assert np.allclose(summed, explained.transformed, atol=1e-9)
    prices = predict_rows(model, X)
    for hour in range(24):
        rows = (X[HOUR] == hour).to_numpy()
        back = model[hour].target.back(explained.transformed[rows].to_numpy()[:, None])
        assert np.allclose(back.ravel(), prices[rows])


def test_each_sequence_starts_at_the_smallest_penalty_that_empties_every_hour():
    """Badly scaled, the sequence would begin far from the empty model, or inside it.

    Like a scale without centring or of a single hour; the grid would look just as good.
    """
    from sklearn.linear_model import ElasticNetCV

    from xai_epf.run.elastic_net_search import _penalties

    # That a little below it the model is no longer empty cannot be checked by fitting:
    # the solver returns the empty model while the difference fits within its tolerance.
    # It is compared with the first penalty of `ElasticNetCV`, hour by hour.
    X, y = per_hour_table()
    for mixing, steps in _penalties(X, y).items():
        theirs = [
            ElasticNetCV(l1_ratio=mixing, alphas=2, cv=2).fit(design, target).alphas_[0]
            for design, target in (
                _prepared(X.iloc[rows], y.iloc[rows])[1:] for rows in _by_hour(X)
            )
        ]
        assert np.isclose(steps[0], max(theirs), rtol=1e-9)
        top = fit_rows(X, y, steps[0], mixing)
        assert max(np.abs(hour.model.coefficients).max() for hour in top) < 1e-12


def test_each_hours_design_is_standardized_over_its_fitting_rows():
    """Without standardizing, the penalty would weigh each column by its scale.

    As `lasso.m` does with those of Uniejewski et al. (2016), the dummies too.
    """
    X, y = per_hour_table()
    for rows in _by_hour(X):
        _, design, _ = _prepared(X.iloc[rows], y.iloc[rows])
        assert np.allclose(design.mean(axis=0), 0, atol=1e-12)
        assert np.allclose(design.std(axis=0), 1)


# The solar forecast at 20 h: zero more than half of the days, thousands of MW the
# rest, so that its MAD is zero although it moves.
EVENING_SOLAR = np.array([0.0] * 6 + [900.0, 2500.0, 4641.0, 1200.0])


def test_the_scaler_round_trips():
    values = np.array([[0.0, 5.0], [100.0, -3.0]])
    scaler = _Scaler(values, ["a", "b"])
    assert np.allclose(scaler.back(scaler.forward(values)), values)


def test_each_column_gets_its_own_median_and_spread():
    # A column around 0 and another around 1000. With a shared median, the first column
    # would be left all shifted downwards.
    values = np.array([[0.0, 1000.0], [1.0, 1002.0], [2.0, 1004.0], [3.0, 1006.0]])
    scaler = _Scaler(values, ["a", "b"])
    assert list(scaler.median) == [1.5, 1003.0]
    transformed = scaler.forward(values)
    assert abs(transformed[:, 0].mean()) < 1e-9
    assert abs(transformed[:, 1].mean()) < 1e-9
    assert np.allclose(scaler.back(transformed), values)


def test_a_column_without_mad_is_refused_unless_the_caller_declares_the_fallback():
    values = np.column_stack([np.arange(10.0), EVENING_SOLAR])
    with pytest.raises(Refusal):
        _Scaler(values, ["a", "b"])
    scaler = _Scaler(values, ["a", "b"], std_where_flat=True)
    assert scaler.scale[1] == np.std(EVENING_SOLAR)
    assert np.allclose(scaler.back(scaler.forward(values)), values)


def test_the_fallback_still_refuses_a_column_that_never_moves():
    flat = np.column_stack([np.arange(10.0), np.zeros(10)])
    with pytest.raises(Refusal, match="1 column has no dispersion .*, b$"):
        _Scaler(flat, ["a", "b"], std_where_flat=True)


@pytest.mark.parametrize("ceiling, why", [(1, "ceiling"), (None, "tolerance")])
def test_a_fits_stop_follows_from_its_hours_iterations(monkeypatch, ceiling, why):
    from xai_epf.run import elastic_net_train, hyperparameters, regression

    if ceiling is not None:
        monkeypatch.setattr(hyperparameters, "MAX_ITER", ceiling)
    X, y = per_hour_table()
    found, _ = elastic_net_train._stopped(
        regression.iterations(fit_rows(X, y, PENALTY, MIXING))
    )
    assert found == why
