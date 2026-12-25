"""The label each thing takes in the figures.

A group of columns, with its unit, a column of the calendar and a family.
"""

from xai_epf.shared.calendar.calendar_columns import (
    DAY_OF_WEEK,
    DAY_OF_WEEK_COLUMNS,
    HOUR,
)
from xai_epf.shared.groups.seriesless_groups import CALENDAR, DATE
from xai_epf.shared.units import UNITLESS

# What each group that comes from no series is called in the figures, and the unit of
# its values.
_SERIESLESS = {CALENDAR: ("calendari", UNITLESS), DATE: ("comptador de dies", "dies")}

# What each column of the calendar is called in the figures; day 0 of the week is
# Monday.
_WEEKDAYS = (
    "dilluns",
    "dimarts",
    "dimecres",
    "dijous",
    "divendres",
    "dissabte",
    "diumenge",
)
CALENDAR_LABELS = {
    HOUR: "hora del dia",
    DAY_OF_WEEK: "dia de la setmana",
    **dict(zip(DAY_OF_WEEK_COLUMNS, _WEEKDAYS, strict=True)),
}

# What each family is called in the figures.
FAMILY_LABELS = {
    "dnn": "xarxa neuronal",
    "elastic_net": "elastic net",
    "lightgbm": "arbre",
    "date_probe": "sonda de datació",
    "floor": "sòl",
    "naive_similar_day": "dia similar",
    "naive_previous_week": "setmana anterior",
    "naive_previous_day": "dia anterior",
}


def group(name: str) -> tuple[str, str]:
    """Return the label and the unit of a group of columns.

    The label is the name of its series, and at a lag followed by the day, `, D-1`; the
    unit, that of its series in the dataset.
    """
    from xai_epf.shared.groups import series_groups
    from xai_epf.shared.information_sets.information import SERIES, kind_of

    if name in _SERIESLESS:
        return _SERIESLESS[name]
    series, lag = series_groups.groups()[name]
    label = SERIES[series].label + (f", D-{lag}" if lag else "")
    return label, kind_of(series).unit
