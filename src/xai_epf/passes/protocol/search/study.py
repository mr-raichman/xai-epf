"""What a search's study keeps, by which it is told whether another made it.

A search goes on over other code or other libraries, and never over other matrices,
other rows, another space, other fixed numbers or another `PROJECT_SEED`: its trials
could not be compared.
"""

import datetime as dt
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from xai_epf.door import Door
from xai_epf.information_sets import Resolved
from xai_epf.passes.models.family import Tried
from xai_epf.records import plain

if TYPE_CHECKING:
    from xai_epf.outside.optuna import Study, Trial

# How each thing a study keeps of its search is told, where it is not the present one.
_OTHERWISE = {
    "made_on": "on other rows",
    "space": "on another space",
    "fixed": "with other fixed numbers",
    "PROJECT_SEED": "with another PROJECT_SEED",
}


class Making(NamedTuple):
    """What the study of a family at a seed is made on, as JSON gives it back.

    `made_on` is its rows: the information set, the columns of its matrix, and how the
    days are dealt. `matrices` is the fingerprint of the matrices, which each trial
    keeps and not the study.
    """

    made_on: object
    space: object
    fixed: object
    matrices: str


def making(
    family: str,
    seed: int,
    columns: Iterable[str],
    deleted: Collection[dt.date],
    information_set: Resolved,
    matrices: str,
) -> Making:
    """Return what the study of a family at a seed is to be made on.

    `columns` are those of the matrix it is searched on, `deleted` the days not dealt,
    and `matrices` the fingerprint of the matrices.
    """
    from xai_epf.information_sets import described
    from xai_epf.parameters import DEVELOPMENT, SHARES
    from xai_epf.passes.models.families import FAMILIES, SEARCHERS

    made_on = {
        "information": described(
            information_set.name, information_set.series, information_set.reference
        ),
        "columns": list(columns),
        "period": DEVELOPMENT,
        "deleted": list(deleted),
        "shares": SHARES,
        "gap": information_set.gap,
        # The days themselves: another derivation, or another version of NumPy, would
        # split others with the same seed.
        "split": _dealt(seed, deleted, information_set.gap),
    }
    return Making(
        plain(made_on),
        plain(SEARCHERS[family].space),
        plain(FAMILIES[family].fixed),
        matrices,
    )


def _dealt(seed: int, deleted: Collection[dt.date], gap: int) -> str:
    """Return the fingerprint of the days a seed deals to each part, in ISO."""
    from xai_epf.fingerprint import fingerprint
    from xai_epf.passes import split
    from xai_epf.records import encoded

    parts = split.split(seed, deleted, gap)
    return fingerprint(
        [encoded([days.strftime("%Y-%m-%d").tolist() for days in parts])]
    )


def made_otherwise(study: "Study", making: Making) -> str | None:
    """Return in what a study was made otherwise than as `making`, or `None`.

    What a study does not say, it was made with another.
    """
    made = study.attributes()
    for name, value in _kept(making.made_on, making.space, making.fixed).items():
        if made.get(name) != value:
            return _OTHERWISE[name]
    of_trials = {
        one.attributes.get("matrices") for one in study.completed() + study.diverged()
    }
    return "on other matrices" if of_trials - {making.matrices} else None


def _kept(made_on: object, space: object, fixed: object) -> dict[str, object]:
    """Return what a study keeps of its search, by its names there."""
    from xai_epf.parameters import PROJECT_SEED

    return {
        "made_on": made_on,
        "space": space,
        "fixed": fixed,
        "PROJECT_SEED": PROJECT_SEED,
    }


def opened(
    door: Door,
    store: Path,
    family: str,
    seed: int,
    grid: Mapping[str, Sequence[float]] | None,
    making: Making,
) -> "Study":
    """Return the study of a family at a seed kept in `store`, made if it is not there.

    One made otherwise is refused. Of a `grid`, the point of each trial that failed
    without diverging is to be asked again.
    """
    from xai_epf import Refusal, paths
    from xai_epf.outside import optuna

    study = optuna.created(door, store, family, seed, grid)
    if not study.count():
        kept = _kept(making.made_on, making.space, making.fixed)
        for name, value in kept.items():
            study.keep(name, value)
    why = made_otherwise(study, making)
    if why is not None:
        raise Refusal(f"the study was made {why}; delete {paths.relative(store)}")
    if grid is not None:
        study.requeue()
    return study


def told(trial: "Trial", result: Tried, fingerprints: dict[str, str]) -> bool:
    """End a trial with what it gave, kept in its study, and say whether it diverged.

    It has if its score is not finite. Beside its numbers and where its fit stopped, it
    keeps the machine's load as it returns and the `fingerprints` of what made it.
    """
    import math

    from xai_epf import machine

    attributes = {
        "numbers": plain(result.numbers),
        **{name: plain(value) for name, value in result.stop.items()},
        "load": machine.load(),
        **fingerprints,
    }
    if math.isfinite(result.score):
        trial.tell(attributes, result.score)
        return False
    # Optuna also fails a trial that receives a NaN, but warns of it above the block and
    # leaves it the same as an abandoned one.
    trial.diverge(attributes)
    return True
