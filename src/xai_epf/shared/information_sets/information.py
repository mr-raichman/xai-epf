"""The information sets: the series the models read, and at which lags.

It is the only thing edited to change an input. Each series is declared once, in
`SERIES`, and its kind decides, with no other declaration, how it is downloaded, how
it is filled and how the models and the figures read it. Each information set is
written whole, and none is special. The calendar always enters, and is of no set.
"""

from typing import Any, NamedTuple

from xai_epf import Refusal


class Kind(NamedTuple):
    """What a series' kind decides.

    How ESIOS aggregates it each hour, `average` or `sum`; the geography taken from it
    and, with `only`, whether it must be the only one of the file or, without, whether
    it is chosen among those it carries; with `anchored`, whether an hour ESIOS does not
    publish is zero there where the anchor publishes it, and those of the blackout are
    its only declared gap; with `at_the_hour`, whether the tree and the elastic net read
    its value at the row's hour, and if not the 24 hours; and the unit of its values.
    """

    aggregation: str
    geography: str
    only: bool
    anchored: bool
    at_the_hour: bool
    unit: str


KINDS = {
    # The day-ahead market's price, chosen among the six geographies of its file.
    "price": Kind(
        "average",
        "España",
        only=False,
        anchored=False,
        at_the_hour=False,
        unit="EUR/MWh",
    ),
    # Red Eléctrica's D+1 forecasts.
    "forecast": Kind(
        "average", "Península", only=True, anchored=False, at_the_hour=True, unit="MW"
    ),
    # The base operating schedule (PBF), in MWh per hour: since 2025-10-01 ESIOS serves
    # it as energy per quarter hour, and the mean would be a quarter of it.
    "schedule": Kind(
        "sum", "Península", only=True, anchored=True, at_the_hour=True, unit="MWh"
    ),
}


class _Target(NamedTuple):
    """What is predicted: ESIOS's number of the price and the name of its series.

    And what it is called in the figures, and the series that weighs each hour in the
    reference.
    """

    id: int
    name: str
    label: str
    weights: str


_TARGET = _Target(600, "price", "preu", "demand_fcst")
PRICE = _TARGET.name

# The day the reference reads, in days before delivery: the mean of the day before's
# price, each hour weighted by the same day's demand forecast.
REFERENCE_LAG = 1


class _Series(NamedTuple):
    """A series: the ESIOS indicators it sums, in the order they are summed in.

    And its kind, and what it is called in the figures, the dataset's with its first
    letter in capitals.
    """

    ids: list[int]
    kind: str
    label: str


# Each series, only once, in the order of the dataset's columns. The solar is only the
# photovoltaic. The hydro is that of the hydro management units (UGH) and that outside
# them, with the pumped storage's turbine output minus its consumption, which ESIOS
# saves as negative. The gas is the combined cycle, the steam plants and the
# cogeneration, and the coal, the anthracite and the sub-bituminous.
SERIES = {
    PRICE: _Series([_TARGET.id], "price", _TARGET.label),
    "demand_fcst": _Series([1775], "forecast", "demanda prevista"),
    "solar_fcst": _Series([1779], "forecast", "fotovoltaica prevista"),
    "wind_fcst": _Series([1777], "forecast", "eòlica prevista"),
    "hydro_sched": _Series([1, 2, 3, 25], "schedule", "hidràulica programada"),
    "nuclear_sched": _Series([4], "schedule", "nuclear programada"),
    "gas_sched": _Series([9, 11, 17], "schedule", "gas programat"),
    "coal_sched": _Series([7, 8], "schedule", "carbó programat"),
}


class _InformationSet(NamedTuple):
    """An information set as it is declared.

    The series of `SERIES` it reads, in the order of their columns in the matrices, each
    with the days before delivery on which it enters; and whether the explained families
    predict there the distance of each hour to the reference.
    """

    series: dict[str, list[int]]
    reference: bool


# Each information set, by the name `--set` takes. The D+1 forecasts enter on the day
# delivered and the day before, so that a model compares what the day before's price
# did with what the day's will do; the schedule, the day before, closed two days before
# and within everyone's reach before the auction's close.
_WITH_PRICE = _InformationSet(
    {
        PRICE: [1],
        "demand_fcst": [0, 1],
        "solar_fcst": [0, 1],
        "wind_fcst": [0, 1],
        "hydro_sched": [1],
        "nuclear_sched": [1],
        "gas_sched": [1],
        "coal_sched": [1],
    },
    reference=False,
)
_WITHOUT_PRICE = _InformationSet(
    {
        "demand_fcst": [0, 1],
        "solar_fcst": [0, 1],
        "wind_fcst": [0, 1],
        "hydro_sched": [1],
        "nuclear_sched": [1],
        "gas_sched": [1],
        "coal_sched": [1],
    },
    reference=True,
)

# Each information set by the name `--set` takes, in the order they are listed.
_SETS = {"WITH_PRICE": _WITH_PRICE, "WITHOUT_PRICE": _WITHOUT_PRICE}


class Resolved(NamedTuple):
    """A resolved information set: its name, and its series with the lags, as declared.

    And the series that weighs the reference, or `None` if it has none; and the days
    that leave training on each side of a held-out week, the longest lag at which the
    price enters, as an input or for the reference, because a held-out week and the days
    that read its price look at each other.
    """

    name: str
    series: dict[str, list[int]]
    reference: str | None
    gap: int


def _resolved(name: str, declared: _InformationSet) -> Resolved:
    """Return the information set `declared`, named `name`, resolved, unchecked."""
    reference = _TARGET.weights if declared.reference else None
    lags = declared.series.get(PRICE, ())
    gap = max((*lags, *((REFERENCE_LAG,) if reference else ())), default=0)
    return Resolved(name, declared.series, reference, gap)


def _refused(found: dict[str, Resolved]) -> None:
    """Refuse `SERIES` or some resolved information sets, `found`, that are unusable.

    It says the first reason it finds: of `SERIES` before any set's, and of each set in
    its order.
    """
    for name, row in SERIES.items():
        if row.kind not in KINDS:
            raise Refusal(
                f'the series {name} has a kind that does not exist, "{row.kind}"; the '
                f"kinds: {', '.join(KINDS)}"
            )
    for one in found.values():
        _refuse_series(one.name, one.series)
    if any(one.reference for one in found.values()) and _TARGET.weights not in SERIES:
        raise Refusal(
            f"the reference is weighed with {_TARGET.weights}, which SERIES does not "
            f"have"
        )


def _refuse_series(set_name: str, series: dict[str, list[int]]) -> None:
    """Refuse an information set, `set_name`, whose `series` cannot be read.

    One that `SERIES` lacks, two that sum the same indicator, or a lag that cannot be.
    """
    ids: dict[int, str] = {}
    columns: set[str] = set()
    for name, lags in series.items():
        if name not in SERIES:
            raise Refusal(
                f"{set_name} reads the series {name}, which SERIES does not have"
            )
        _sum_ids(ids, set_name, name)
        _make_columns(columns, set_name, name, lags)


def _sum_ids(ids: dict[int, str], set_name: str, name: str) -> None:
    """Put in `ids`, the series that sums each indicator, those of the series `name`.

    An indicator that is already there is refused.
    """
    for number in SERIES[name].ids:
        if number in ids:
            raise Refusal(
                f"the indicator {number} is in two series of {set_name}, "
                f"{ids[number]} and {name}"
            )
        ids[number] = name


def _make_columns(columns: set[str], set_name: str, name: str, lags: list[int]) -> None:
    """Put in `columns` the one a series makes at each of its lags.

    A negative lag is refused, as are the price on the day predicted and a column that
    is already there.
    """
    from xai_epf.shared.information_sets.series_column import column

    for lag in lags:
        if lag < 0:
            raise Refusal(f"the series {name} of {set_name} has a negative lag, {lag}")
        if name == PRICE and lag == 0:
            raise Refusal(
                f"the price enters {set_name} at lag 0, the day that is predicted"
            )
        built = column(name, lag)
        if built in columns:
            raise Refusal(f"the column {built} is made twice in {set_name}")
        columns.add(built)


def kind_of(name: str) -> Kind:
    """Return the kind of a series, by its name, and all it decides."""
    return KINDS[SERIES[name].kind]


def every() -> dict[str, Resolved]:
    """Return each resolved information set, by its name, if all can be used.

    The sets are those of `_SETS`, in their order.
    """
    found = {name: _resolved(name, value) for name, value in _SETS.items()}
    _refused(found)
    return found


def recorded(
    set_name: str, series: dict[str, list[int]], reference: str | None
) -> dict[str, Any]:
    """Return a resolved information set as the records save it.

    Its name; of each of its `series`, the indicators, the kind and the lags, without
    the figure names; what is predicted; and the series that weighs the reference, or
    `None`.
    """
    return {
        "name": set_name,
        "series": {
            name: {"ids": SERIES[name].ids, "kind": SERIES[name].kind, "lags": lags}
            for name, lags in series.items()
        },
        "target": {"id": _TARGET.id, "name": _TARGET.name},
        "reference": reference,
    }
