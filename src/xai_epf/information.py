"""The series and the information sets: what ESIOS is asked, what a model may read.

It is the only thing edited to change an input. Each series is declared once, in
`SERIES`, and its kind decides, with no other declaration, how it is downloaded, how
it is filled and how the models and the figures read it. Each information set is
written whole, and none is special. The calendar always enters, and is of no set.
"""

from typing import NamedTuple

from xai_epf.units import PRICE_UNITS


class Kind(NamedTuple):
    """What a series' kind decides.

    How ESIOS aggregates it each hour, `average` or `sum`; the geography taken from it
    and, with `only`, whether it must be the only one of the file or, without, whether
    it is chosen among those it carries; with `anchored`, whether an hour ESIOS does not
    publish is zero there where the anchor publishes it, and those of the blackout are
    the only ones declared absent; with `at_the_hour`, whether the tree and the elastic
    net read its value at the row's hour, and if not the 24 hours; and the unit of its
    values.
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
        unit=PRICE_UNITS,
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

    And what it is called in the figures, and the series that weighs each hour of the
    reference.
    """

    id: int
    name: str
    label: str
    weights: str


TARGET = _Target(600, "price", "preu", "demand_fcst")
PRICE = TARGET.name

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
    PRICE: _Series([TARGET.id], "price", TARGET.label),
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
    predict there the distance of each hour to the reference. `meaning` is what it is,
    in a line for who chooses one.
    """

    series: dict[str, list[int]]
    reference: bool
    meaning: str


# Each information set by the name `--set` takes, in the order they are listed. The D+1
# forecasts enter on the day delivered and the day before, so that a model compares what
# the day before's price did with what the day's will do; the schedule, the day before,
# closed two days before and within everyone's reach before the auction's close.
SETS = {
    "WITH_PRICE": _InformationSet(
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
        meaning="the previous day's price, the forecasts of demand, solar and wind, "
        "and the previous day's schedule",
    ),
    "WITHOUT_PRICE": _InformationSet(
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
        meaning="the forecasts of demand, solar and wind, and the previous day's "
        "schedule, to predict how far the price is from the previous day's mean",
    ),
}
