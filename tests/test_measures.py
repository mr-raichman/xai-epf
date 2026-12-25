import numpy as np
import pytest

from xai_epf.shared.tables.measures import summarised
from xai_epf.shared.calendar.hour_columns import HOUR_COLUMNS
from xai_epf.shared.tables.part_ii_main import part_ii_main
from xai_epf.shared.tables.part_ii_secondary import part_ii_secondary


def test_a_group_sums_its_columns_before_the_absolute_value():
    from xai_epf.shared.tables.measures import _importances

    # Two columns of the same group that cancel out: by column they weigh, as a group
    # not.
    values = np.array([[1.0, -1.0, 2.0], [1.0, -1.0, -2.0]])
    by_column, by_group = _importances(values, np.array(["a", "a", "b"]))
    assert np.allclose(by_column, [0.25, 0.25, 0.5])
    assert by_group == {"a": 0.0, "b": 1.0}


def test_the_networks_forecast_is_paired_with_its_own_hour():
    from xai_epf.shared.shared.saved_explanations.contribution_pairs import pairs
    from xai_epf.shared.shared.saved_explanations.contributions import contributions

    # The contribution of the column of hour k to the output of hour h is worth 100 k +
    # h: the pair at the hour must take only those of k equal to h. Another column in
    # front, so that the position of a column does not coincide with its hour.
    columns = ["other"] + [f"demand_fcst_{hour}" for hour in HOUR_COLUMNS]
    days = 2
    values = np.zeros((days, len(columns), 24))
    for k in range(24):
        for h in range(24):
            values[:, k + 1, h] = 100 * k + h + 1000 * np.arange(days)
    inputs = np.arange(days * len(columns), dtype=float).reshape(days, len(columns))
    model = {
        "values": values,
        "columns": np.array(columns),
        "inputs": inputs,
        "groups": np.array(["other"] + ["demand_fcst"] * len(HOUR_COLUMNS)),
    }
    x, y = pairs(model, contributions(model), "demand_fcst")
    expected_y = [101 * h + 1000 * d for d in range(days) for h in range(24)]
    expected_x = [inputs[d, h + 1] for d in range(days) for h in range(24)]
    assert np.array_equal(y, expected_y)
    assert np.array_equal(x, expected_x)


def test_a_model_s_shares_slope_and_doubled_interactions_by_hand():
    # Two rows. By group, the summed contributions: demand 2 and 6, the price 1 + 1 and
    # -1 + 3, the calendar -1 and 1; means of the absolute value 4, 2 and 1, shares of
    # 7. The demand at 1 and 3 GW contributes 2 and 6: slope 2 per GW. Interactions of
    # the demand with the two columns of the price, 1 + 1 and -1 + 3, and with the
    # calendar, -1 and 1: the double, of mean 4 and 2.
    values = np.array([[2.0, 1.0, 1.0, -1.0], [6.0, -1.0, 3.0, 1.0]])
    interactions = np.zeros((2, 4, 4))
    interactions[:, 0, 1] = [1.0, -1.0]
    interactions[:, 0, 2] = [1.0, 3.0]
    interactions[:, 0, 3] = [-1.0, 1.0]
    model = {
        "values": values,
        "inputs": np.array([[1000.0, 0, 0, 0], [3000.0, 0, 0, 0]]),
        "columns": np.array(
            ["demand_fcst", "price_lag1_h00", "price_lag1_h01", "hour"]
        ),
        "groups": np.array(["demand_fcst", "price_lag1", "price_lag1", "calendar"]),
        "unit": np.array("EUR/MWh"),
        "interactions": interactions,
    }
    found = summarised(model)
    assert found["shares"] == pytest.approx(
        {"demand_fcst": 4 / 7, "price_lag1": 2 / 7, "calendar": 1 / 7}
    )
    assert list(found["shares"]) == ["demand_fcst", "price_lag1", "calendar"]
    assert found["slopes"] == {"demand_fcst": pytest.approx(2.0)}
    assert found["partners"] == {"demand_fcst": {"price_lag1": 4.0, "calendar": 2.0}}
    assert summarised(model | {"values": np.zeros_like(values)}) is None


def test_a_column_is_selected_at_an_hour_where_any_row_contributes():
    # Two days of 24 hours: the column `y` contributes only at 5 of the second.
    values = np.ones((48, 2))
    values[:, 1] = 0.0
    values[24 + 5, 1] = 0.3
    model = {
        "values": values,
        "inputs": np.zeros((48, 2)),
        "columns": np.array(["x", "y"]),
        "groups": np.array(["calendar", "calendar"]),
        "unit": np.array("espai transformat"),
    }
    selected = summarised(model, selection=True)["selected"]
    assert selected[:, 0].all() and np.flatnonzero(selected[:, 1]).tolist() == [5]


def _summary(shares, slopes, **fields):
    """Return what `summarised` would of a model, with the groups `a`, `b` and `c`."""
    return {
        "shares": dict(zip("abc", shares, strict=True)),
        "slopes": dict(zip("bc", slopes, strict=True)),
        "unit": "espai transformat",
    } | fields


def _measured(rows, measure, **keys):
    """Return the value of each row of a measure that has the keys."""
    return [
        row["value"]
        for row in rows
        if row["measure"] == measure
        and all(row.get(key) == value for key, value in keys.items())
    ]


def test_each_seed_counts_once_and_one_showing_nothing_counts_against():
    """The elastic net leaves whole groups at zero, like the nuclear and the coal."""
    # Seed 0, two models: shares of `a` 0.6 and 0.4, mean 0.5, tied with `b`; slopes of
    # `b` 2 and 4, mean 3. Seed 1: one model, `a` 0.7, slope of `b` -1, and one without
    # contribution. Seed 2: no model with contribution. `c` is zero everywhere. The mean
    # of the slope of `b`, 1, positive: against it seed 1, negative, and 2. `a` above
    # `b` at the mean, 0.6 against 0.4: against it 0, tied, and 2. That of `c`, 0, has
    # no sign: the three against it.
    selected = np.zeros((24, 2), dtype=bool)
    selected[:, 0] = True
    fits = {
        (0, 0): _summary(
            (0.6, 0.4, 0.0), (2.0, 0.0), columns=["x", "y"], selected=selected
        ),
        (0, 1): _summary(
            (0.4, 0.6, 0.0),
            (4.0, 0.0),
            columns=["x", "y"],
            selected=selected | (np.arange(24) == 5)[:, None],
        ),
        (1, 0): _summary(
            (0.7, 0.3, 0.0), (-1.0, 0.0), columns=["x", "y"], selected=selected
        ),
        (1, 1): None,
        (2, 0): None,
        (2, 1): None,
    }
    rows = part_ii_main({"elastic_net": fits}, {"elastic_net": {"selection": True}})
    assert _measured(rows, "share", subject="a") == [0.5, 0.7]
    assert _measured(rows, "share_mean", subject="a") == [pytest.approx(0.6)]
    # Sample deviation of 0.5 and 0.7: √((0.1² + 0.1²) / 1).
    assert _measured(rows, "share_std", subject="a") == [pytest.approx(0.02**0.5)]
    assert _measured(rows, "slope_mean", subject="b") == [1.0]
    assert _measured(rows, "sign", subject="b") == [1]
    assert _measured(rows, "sign_against", subject="b") == [2]
    assert _measured(rows, "sign", subject="c") == [0]
    assert _measured(rows, "sign_against", subject="c") == [3]
    assert _measured(rows, "order_against", subject="a", other_subject="b") == [2]
    assert _measured(rows, "order_against", subject="a", other_subject="c") == [1]
    assert _measured(rows, "models_without_contribution") == [0, 1, 2]
    assert _measured(rows, "selection", subject="y", hour=5) == [pytest.approx(1 / 3)]
    assert _measured(rows, "selection", subject="x") == [1.0] * 25
    assert all(row.get("rank") is None for row in rows if row["measure"] == "share")


def test_a_partner_counts_where_it_is_among_a_seed_s_three_strongest():
    # At seed 0 the three strongest with `s` are `g1`, `g3` and `g2`; at 1, `g2`, `g4`
    # and `g1`. The strength of `g1`, 3 and 1, of mean 2.
    first = {"g1": 3.0, "g2": 1.0, "g3": 2.0, "g4": 0.5}
    second = {"g1": 1.0, "g2": 4.0, "g3": 0.2, "g4": 3.0}
    fits = {
        (0, 0): _summary((0.5, 0.5, 0.0), (1.0, 1.0), partners={"s": first}),
        (0, 1): _summary((0.5, 0.5, 0.0), (1.0, 1.0)),
        (1, 0): _summary((0.5, 0.5, 0.0), (1.0, 1.0), partners={"s": second}),
    }
    rows = part_ii_main({"lightgbm": fits}, {"lightgbm": {}})
    seeds = {
        group: _measured(rows, "partner_seeds", subject="s", other_subject=group)
        for group in first
    }
    assert seeds == {"g1": [2], "g2": [2], "g3": [1], "g4": [1]}
    assert _measured(rows, "partner_strength_mean", other_subject="g1") == [2.0]
    assert _measured(rows, "partner_strength", seed=1, other_subject="g4") == [3.0]


def test_a_seed_s_stability_by_hand():
    from xai_epf.shared.tables import _stability

    # Two models, two rows, one group: 1 and 3, and 3 and 3. Sample deviation of each
    # row, √2 and 0, of mean √2 / 2; mean absolute contribution (1 + 3 + 3 + 3) / 4.
    models = [
        {"rows": np.array([[1.0], [3.0]]), "magnitudes": {"a": 2.0}},
        {"rows": np.array([[3.0], [3.0]]), "magnitudes": {"a": 3.0}},
    ]
    deviation, magnitude = _stability(models)["a"]
    assert deviation == pytest.approx(2**0.5 / 2) and magnitude == 2.5
    assert np.isnan(_stability(models[:1])["a"][0])


def test_a_group_order_writes_a_tie_as_one():
    """The elastic net leaves two groups at zero, and neither goes above the other."""
    from xai_epf.shared.tables.part_ii_secondary import _order

    assert _order({"a": 0.25, "b": 0.5, "c": 0.25}) == "b > a = c"


def test_the_secondary_measures_by_hand():
    # Three models, two at seed 0. Shares (0.6, 0.3, 0.1), (0.4, 0.5, 0.1) and (0.7,
    # 0.2, 0.1): ranks (3, 2, 1), (2, 3, 1) and (3, 2, 1), Spearman 0.5, 1 and 0.5, of
    # mean 2 / 3; two orders, one of two models. Between seeds, of the share of `a`, 6,
    # 4 and 7 tenths: 24 / 42 of the sum of squares. Magnitudes of `a` and `b`, 2 and 1,
    # 1 and 2, 3 and 1: differences 1, -1 and 2, of positive mean, and one model
    # against.
    fits = {
        (0, 0): _summary(
            (0.6, 0.3, 0.1), (1.0, 1.0), magnitudes={"a": 2.0, "b": 1.0, "c": 0.1}
        ),
        (0, 1): _summary(
            (0.4, 0.5, 0.1), (1.0, 1.0), magnitudes={"a": 1.0, "b": 2.0, "c": 0.1}
        ),
        (1, 0): _summary(
            (0.7, 0.2, 0.1), (1.0, 1.0), magnitudes={"a": 3.0, "b": 1.0, "c": 0.1}
        ),
        (1, 1): None,
    }
    stabilities = {"lightgbm": {0: {name: (0.1, 1.0) for name in "abc"}}}
    rows = part_ii_secondary({"lightgbm": fits}, stabilities, {})
    assert _measured(rows, "spearman_mean") == [pytest.approx(2 / 3)]
    assert _measured(rows, "group_order") == [2, 1]
    assert _measured(rows, "group_order", subject="b > a > c") == [1]
    assert _measured(rows, "between_seeds_share", subject="a") == [pytest.approx(4 / 7)]
    assert _measured(rows, "flip_rate", subject="a", other_subject="b") == [
        pytest.approx(1 / 3)
    ]
    assert _measured(rows, "stability_index", subject="a") == [pytest.approx(0.1)]
    assert len(_measured(rows, "model_share")) == 9
    # The slopes, all 1, have no dispersion.
    assert np.isnan(_measured(rows, "between_seeds_slope", subject="b")[0])


def test_two_families_agreements_by_hand():
    # Shares (0.5, 0.3, 0.2) and (0.2, 0.3, 0.5): opposite rankings, -1, no pair in
    # agreement, the first three the same but only the middle one at its place; slopes
    # (1, -1) and (1, 1), one sign of two.
    magnitudes = {"a": 1.0, "b": 2.0, "c": 3.0}
    first = {(0, 0): _summary((0.5, 0.3, 0.2), (1.0, -1.0), magnitudes=magnitudes)}
    second = {(0, 0): _summary((0.2, 0.3, 0.5), (1.0, 1.0), magnitudes=magnitudes)}
    stabilities = {
        family: {0: {name: (0.1, 1.0) for name in "abc"}}
        for family in ("dnn", "lightgbm")
    }
    rows = part_ii_secondary({"dnn": first, "lightgbm": second}, stabilities, {})
    found = {
        name: _measured(rows, name, family="dnn", other_family="lightgbm", seed=0)
        for name in (
            "rank_correlation",
            "pairwise_rank_agreement",
            "feature_agreement",
            "rank_agreement",
            "sign_agreement",
        )
    }
    assert found == {
        "rank_correlation": [pytest.approx(-1.0)],
        "pairwise_rank_agreement": [0.0],
        "feature_agreement": [1.0],
        "rank_agreement": [pytest.approx(1 / 3)],
        "sign_agreement": [0.5],
    }


def test_two_families_agreements_pair_their_groups_by_name():
    """Each family orders groups as its matrix, and they were compared by position."""
    magnitudes = {"a": 1.0, "b": 2.0, "c": 3.0}
    first = {(0, 0): _summary((0.5, 0.3, 0.2), (1.0, -1.0), magnitudes=magnitudes)}
    shuffled = _summary((0.2, 0.3, 0.5), (1.0, 1.0), magnitudes=magnitudes)
    shuffled["shares"] = {name: shuffled["shares"][name] for name in "cab"}
    shuffled["slopes"] = {name: shuffled["slopes"][name] for name in "cb"}
    stabilities = {
        family: {0: {name: (0.1, 1.0) for name in "abc"}}
        for family in ("dnn", "lightgbm")
    }
    rows = part_ii_secondary(
        {"dnn": first, "lightgbm": {(0, 0): shuffled}}, stabilities, {}
    )
    assert _measured(rows, "rank_correlation", family="dnn", seed=0) == [
        pytest.approx(-1.0)
    ]
    assert _measured(rows, "sign_agreement", family="dnn", seed=0) == [0.5]


def test_the_late_evening_and_the_own_hour_by_hand():
    # One day: the column of hour k of the price contributes k + 100 h to the predicted
    # hour h. At the same hour, 101 h; on average at 21, 22 and 23, 22 + 100 h.
    hours = np.arange(24)
    values = hours[None, :] + 100.0 * hours[:, None]
    model = {
        "values": values,
        "inputs": np.zeros((24, 24)),
        "columns": np.array([f"price_lag1_{hour}" for hour in HOUR_COLUMNS]),
        "groups": np.array(["price_lag1"] * 24),
        "unit": np.array("EUR/MWh"),
    }
    found = summarised(model)
    assert found["own_hour"] == pytest.approx(101.0 * hours)
    assert found["late_evening"] == pytest.approx(22 + 100.0 * hours)


def test_the_date_probe_s_counter_share_by_hand():
    from xai_epf.shared.tables.measures import counter_share

    # Means of the absolute value 1, 2 and 2: the share of the counter is 2 of 5.
    model = {
        "values": np.array([[1.0, -2.0, 3.0], [-1.0, 2.0, -1.0]]),
        "columns": np.array(["price_lag1_h00", "day_counter", "hour"]),
        "groups": np.array(["price_lag1", "date", "calendar"]),
    }
    assert counter_share(model, "day_counter") == pytest.approx(0.4)


def test_a_group_no_model_reads_has_no_stability_index():
    """A group that the elastic net leaves at zero everywhere has no importance."""
    fits = {
        (0, 0): _summary(
            (0.6, 0.4, 0.0), (1.0, 0.0), magnitudes={"a": 2.0, "b": 1.0, "c": 0.0}
        ),
        (0, 1): _summary(
            (0.5, 0.5, 0.0), (2.0, 0.0), magnitudes={"a": 1.0, "b": 1.0, "c": 0.0}
        ),
    }
    stabilities = {
        "elastic_net": {0: {"a": (0.1, 1.5), "b": (0.0, 1.0), "c": (0.0, 0.0)}}
    }
    rows = part_ii_secondary({"elastic_net": fits}, stabilities, {})
    assert np.isnan(_measured(rows, "stability_index", subject="c")[0])
    assert _measured(rows, "stability_index", subject="a") == [pytest.approx(0.1 / 1.5)]
