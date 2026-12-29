"""What each family and each group of columns is called in a figure."""

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

from xai_epf.inputs.columns import CALENDAR, DATE
from xai_epf.inputs.information_sets import Group
from xai_epf.inputs.units import UNITLESS

if TYPE_CHECKING:
    from xai_epf.outside.matplotlib import Panel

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

# Of each group that comes from no series, its label and the unit of its values.
_SERIESLESS = {CALENDAR: ("calendari", UNITLESS), DATE: ("comptador de dies", "dies")}


def of_families(families: Iterable[str]) -> list[str]:
    return [FAMILY_LABELS[family] for family in families]


def title(panels: "Iterable[Panel]", families: Iterable[str]) -> None:
    for panel, label in zip(panels, of_families(families), strict=False):
        panel.title(label)


def with_unit(family: str, unit: str) -> str:
    return f"{FAMILY_LABELS[family]}, en {unit}"


def of_groups(groups: Mapping[str, Group]) -> dict[str, tuple[str, str]]:
    from xai_epf.inputs.information import SERIES
    from xai_epf.inputs.information_sets import kind_of

    return _SERIESLESS | {
        name: (
            SERIES[series].label + (f", D-{lag}" if lag else ""),
            kind_of(series).unit,
        )
        for name, (series, lag) in groups.items()
    }
