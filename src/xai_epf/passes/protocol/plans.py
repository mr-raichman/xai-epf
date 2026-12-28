"""How many configurations of each family a pass fits, and the search they are of."""

from collections.abc import Iterable
from typing import NamedTuple

from xai_epf.passes.models.families import FAMILIES


class Plans(NamedTuple):
    """`kept` is how many configurations of each seed's search a family takes.

    It is 0 of a family that is not searched. `searched` are the families whose searches
    those are, some perhaps not `chosen`.
    """

    chosen: list[str]
    kept: dict[str, int]
    searched: list[str]


def plans(chosen: Iterable[str], best: int) -> Plans:
    from xai_epf.passes.models.families import in_order

    ordered = in_order(set(chosen))
    searches = {FAMILIES[family].searched_as for family in ordered}
    return Plans(
        ordered,
        {family: _kept(family, best) for family in ordered},
        in_order({family for family in searches if family is not None}),
    )


def _kept(family: str, best: int) -> int:
    declared = FAMILIES[family]
    if declared.searched_as is None:
        return 0
    return best if declared.kept is None else declared.kept


def trials(family: str, cap: int | None) -> int:
    from xai_epf.passes.models.families import SEARCHERS

    own = SEARCHERS[family].trials
    return own if cap is None else min(own, cap)


def most(families: Iterable[str], best: int, cap: int | None) -> dict[str, int]:
    """Give the most there can be: trials that diverge or are one model leave fewer."""
    return {
        family: 1
        if (searched := FAMILIES[family].searched_as) is None
        else min(_kept(family, best), trials(searched, cap))
        for family in families
    }


def lacking(families: Iterable[str], columns: Iterable[str]) -> dict[str, list[str]]:
    there = set(columns)
    absent = {
        family: [one for one in FAMILIES[family].reads if one not in there]
        for family in families
    }
    return {family: missing for family, missing in absent.items() if missing}
