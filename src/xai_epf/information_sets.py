"""An information set resolved: its series, its reference, what makes one unusable."""

from collections.abc import Mapping
from typing import Any, NamedTuple

from xai_epf import Refusal
from xai_epf.columns import column
from xai_epf.information import KINDS, PRICE, SERIES, TARGET, Kind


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


class Group(NamedTuple):
    series: str
    lag: int


def every() -> dict[str, Resolved]:
    """Return each information set, by its name, in the order they are declared.

    One of them unusable is a refusal, whichever is asked for.
    """
    from xai_epf.information import SETS

    found = {
        name: _resolved(name, declared.series, weighed=declared.reference)
        for name, declared in SETS.items()
    }
    _refuse_unusable(found)
    return found


def resolved(name: str) -> Resolved:
    found = every()
    if name not in found:
        raise Refusal(
            f'"{name}" is no information set; the information sets: {", ".join(found)}'
        )
    return found[name]


def _resolved(name: str, series: dict[str, list[int]], *, weighed: bool) -> Resolved:
    from xai_epf.information import REFERENCE_LAG

    reference = TARGET.weights if weighed else None
    lags = series.get(PRICE, ())
    gap = max((*lags, *((REFERENCE_LAG,) if reference else ())), default=0)
    return Resolved(name, series, reference, gap)


def _refuse_unusable(found: dict[str, Resolved]) -> None:
    """Refuse for the first reason: of the series before any set's, then set by set."""
    for name, row in SERIES.items():
        if row.kind not in KINDS:
            raise Refusal(
                f'the series {name} has a kind that does not exist, "{row.kind}"; the '
                f"kinds: {', '.join(KINDS)}"
            )
    for one in found.values():
        _refuse_series(one.name, one.series)
    if any(one.reference for one in found.values()) and TARGET.weights not in SERIES:
        raise Refusal(
            f"the reference is weighed with {TARGET.weights}, which SERIES does not "
            f"have"
        )


def _refuse_series(set_name: str, series: dict[str, list[int]]) -> None:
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
    """Put the indicators of a series in `ids`, the series that sums each, once."""
    for number in SERIES[name].ids:
        if number in ids:
            raise Refusal(
                f"the indicator {number} is in two series of {set_name}, "
                f"{ids[number]} and {name}"
            )
        ids[number] = name


def _make_columns(columns: set[str], set_name: str, name: str, lags: list[int]) -> None:
    """Put in `columns` the one a series makes at each of its lags, once."""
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


def kind_of(series: str) -> Kind:
    return KINDS[SERIES[series].kind]


def title(series: str) -> str:
    """Return what a series is called where it opens a figure's title."""
    label = SERIES[series].label
    return label[0].upper() + label[1:]


def groups() -> dict[str, Group]:
    """Return each group of columns some information set makes, by its name."""
    return {
        column(name, lag): Group(name, lag)
        for one in every().values()
        for name, lags in one.series.items()
        for lag in lags
    }


def at_the_hour(groups: Mapping[str, Group]) -> frozenset[str]:
    """Return the groups of which a row of an hour reads one value, its hour's."""
    return frozenset(
        name for name, group in groups.items() if kind_of(group.series).at_the_hour
    )


def described(
    set_name: str, series: dict[str, list[int]], reference: str | None
) -> dict[str, Any]:
    """Return a resolved information set as the records keep it.

    Its indicators and kinds are in it, so that a declaration changed since is seen; the
    names the figures give are not.
    """
    return {
        "name": set_name,
        "series": {
            name: {"ids": SERIES[name].ids, "kind": SERIES[name].kind, "lags": lags}
            for name, lags in series.items()
        },
        "target": {"id": TARGET.id, "name": TARGET.name},
        "reference": reference,
    }
