"""The label each thing takes in the figures.

A group of columns, with its unit, a column of the calendar and a family.
"""

from epf.shared.groups import series_groups
from epf.shared.calendar.calendar_columns import DAY_OF_WEEK, DAY_OF_WEEK_COLUMNS, HOUR
from epf.shared.groups.seriesless_groups import CALENDAR, DATE
from epf.shared.units import UNITLESS
from epf.shared.information_sets.information import KINDS, SERIES

# Cada grup que fa algun information set, amb la seva sèrie i el seu retard.
_GROUPS = series_groups.groups()

# Com es diu cada grup de columnes a les figures: el nom de la seva sèrie, i a un
# retard seguit del dia, ", D-1".
GROUP_LABELS = {
    **{
        name: SERIES[series].label + (f", D-{lag}" if lag else "")
        for name, (series, lag) in _GROUPS.items()
    },
    CALENDAR: "calendari",
    DATE: "comptador de dies",
}

# La unitat de cada grup de columnes, la de la seva sèrie al dataset.
GROUP_UNITS = {
    **{name: KINDS[SERIES[series].kind].unit for name, (series, _) in _GROUPS.items()},
    CALENDAR: UNITLESS,
    DATE: "dies",
}

# Com es diu cada columna del calendari a les figures; el dia 0 de la setmana és el
# dilluns.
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

# Com es diu cada família a les figures.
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
