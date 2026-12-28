"""How many configurations of each family a pass fits, and the search they are of."""

from collections.abc import Iterable
from typing import NamedTuple

from xai_epf.passes.models.families import FAMILIES


class Plans(NamedTuple):
    """What a pass is to fit of the families `chosen`, in the order of all of them.

    `kept` is how many configurations each takes of each seed's search, 0 of one that is
    not searched, which is fitted once a seed with no numbers. `searched` are the
    families whose searches those are, some perhaps not chosen: the date probe has the
    tree searched.
    """

    chosen: list[str]
    kept: dict[str, int]
    searched: list[str]


def plans(chosen: Iterable[str], best: int) -> Plans:
    """Return the plans of a pass that takes the `best` configurations of each seed."""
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
    """Return how many trials a family's search makes at a seed, at most `cap`."""
    from xai_epf.passes.models.families import SEARCHERS

    own = SEARCHERS[family].trials
    return own if cap is None else min(own, cap)


def most(families: Iterable[str], best: int, cap: int | None) -> dict[str, int]:
    """Return how many fits of a seed each family can have, before its search says.

    It says fewer where some of its trials diverge or are the same model.
    """
    return {
        family: 1
        if (searched := FAMILIES[family].searched_as) is None
        else min(_kept(family, best), trials(searched, cap))
        for family in families
    }


def lacking(families: Iterable[str], columns: Iterable[str]) -> dict[str, list[str]]:
    """Return the columns each family reads and `columns` lack, of those that miss any.

    Such a family cannot be fitted.
    """
    there = set(columns)
    absent = {
        family: [one for one in FAMILIES[family].reads if one not in there]
        for family in families
    }
    return {family: missing for family, missing in absent.items() if missing}
