import pytest

from xai_epf import Refusal
from xai_epf.shared.information_sets import information, resolved_set
from xai_epf.shared.information_sets.information import PRICE, SERIES


def _other(monkeypatch, series, reference=False):
    """Put in `information` one more information set, `OTHER`, of `series`."""
    from xai_epf.shared.information_sets.information import _InformationSet

    monkeypatch.setitem(information._SETS, "OTHER", _InformationSet(series, reference))


@pytest.mark.parametrize(
    "series, why",
    [
        (
            {"nuclear_sched": [1], "nuclear_again": [1]},
            (
                "^the indicator 4 is in two series of OTHER, nuclear_sched and "
                "nuclear_again$"
            ),
        ),
        (
            {"oil_sched": [1]},
            "^OTHER reads the series oil_sched, which SERIES does not have$",
        ),
        (
            {PRICE: [1], "price_lag1": [0]},
            "^the column price_lag1 is made twice in OTHER$",
        ),
        (
            {PRICE: [0, 1]},
            "^the price enters OTHER at lag 0, the day that is predicted$",
        ),
        (
            {"demand_fcst": [-1]},
            "^the series demand_fcst of OTHER has a negative lag, -1$",
        ),
    ],
    ids=[
        "indicator twice",
        "series that is not there",
        "column twice",
        "price at lag 0",
        "negative lag",
    ],
)
def test_a_set_that_cannot_be_used_is_refused_whichever_set_is_asked_for(
    monkeypatch, series, why
):
    from xai_epf.shared.information_sets.information import _Series

    # The series of a single case, in the list of all.
    added = {
        "nuclear_again": SERIES["nuclear_sched"],
        "price_lag1": _Series([99], "forecast", ""),
    }
    monkeypatch.setattr(
        information,
        "SERIES",
        SERIES | {name: row for name, row in added.items() if name in series},
    )
    _other(monkeypatch, series)
    with pytest.raises(Refusal, match=why):
        resolved_set.resolved("WITH_PRICE")


def test_a_series_of_an_unknown_kind_is_refused(monkeypatch):
    monkeypatch.setattr(
        information,
        "SERIES",
        SERIES | {"demand_fcst": SERIES["demand_fcst"]._replace(kind="forcast")},
    )
    with pytest.raises(
        Refusal,
        match='^the series demand_fcst has a kind that does not exist, "forcast"; the '
        "kinds: price, forecast, schedule$",
    ):
        information.every()


def test_a_reference_weighed_by_a_series_the_list_lacks_is_refused(monkeypatch):
    monkeypatch.setattr(
        information, "_TARGET", information._TARGET._replace(weights="load_fcst")
    )
    with pytest.raises(
        Refusal, match="^the reference is weighed with load_fcst, which"
    ):
        information.every()


def test_a_name_of_no_set_is_refused_with_the_sets():
    with pytest.raises(
        Refusal,
        match='^"WITHOUT" is no information set; the information sets: '
        "WITH_PRICE, WITHOUT_PRICE$",
    ):
        resolved_set.resolved("WITHOUT")


def test_the_gap_is_the_price_s_longest_lag_in_its_set_the_reference_s_among_them(
    monkeypatch,
):
    """With no price, the reference reads it the day before: the gap cannot be zero."""
    from xai_epf.shared.information_sets.information import _WITH_PRICE

    assert resolved_set.resolved("WITH_PRICE").gap == 1
    assert resolved_set.resolved("WITHOUT_PRICE").gap == 1
    _other(
        monkeypatch,
        {name: lags for name, lags in _WITH_PRICE.series.items() if name != PRICE},
    )
    assert resolved_set.resolved("OTHER").gap == 0
