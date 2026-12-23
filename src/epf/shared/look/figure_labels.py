"""The label each thing takes in the figures.

A group of columns, with its unit, a column of the calendar and a family.
"""

from epf.shared.groups import series_groups
from epf.shared.calendar.calendar_columns import DAY_OF_WEEK, DAY_OF_WEEK_COLUMNS, HOUR
from epf.shared.groups.seriesless_groups import CALENDAR, DATE
from epf.shared.units import UNITLESS
from epf.shared.information_sets.information import KINDS, SERIES

# Each group some information set makes, with its series and its lag.
_GROUPS = series_groups.groups()

# What each group of columns is called in the figures: the name of its series, and at a
# lag followed by the day, ", D-1".
GROUP_LABELS = {
    **{
        name: SERIES[series].label + (f", D-{lag}" if lag else "")
        for name, (series, lag) in _GROUPS.items()
    },
    CALENDAR: "calendari",
    DATE: "comptador de dies",
}

# The unit of each group of columns, that of its series in the dataset.
GROUP_UNITS = {
    **{name: KINDS[SERIES[series].kind].unit for name, (series, _) in _GROUPS.items()},
    CALENDAR: UNITLESS,
    DATE: "dies",
}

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
