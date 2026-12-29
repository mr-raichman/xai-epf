"""What a search's study keeps, by which it is told whether another made it.

A search goes on over other code or other libraries, and never over other matrices,
other rows, another space, other fixed numbers or another `PROJECT_SEED`: its trials
could not be compared.
"""

import datetime as dt
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from xai_epf.files.records import plain
from xai_epf.inputs.information_sets import Resolved
from xai_epf.models.family import Tried
from xai_epf.system import System

if TYPE_CHECKING:
    from xai_epf.outside.optuna import Study, Trial

_OTHERWISE = {
    "made_on": "on other rows",
    "space": "on another space",
    "fixed": "with other fixed numbers",
    "PROJECT_SEED": "with another PROJECT_SEED",
}


class Making(NamedTuple):
    """What a study is made on, as JSON gives it back, so as to be compared.

    `matrices` is their fingerprint, which each trial keeps and not the study.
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
    from xai_epf.inputs.information_sets import described
    from xai_epf.models.families import FAMILIES, SEARCHERS
    from xai_epf.parameters import DEVELOPMENT, SHARES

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
    from xai_epf.files.records import encoded
    from xai_epf.protocol import split
    from xai_epf.utils.fingerprint import fingerprint

    parts = split.split(seed, deleted, gap)
    return fingerprint(
        [encoded([days.strftime("%Y-%m-%d").tolist() for days in parts])]
    )


def made_otherwise(study: "Study", making: Making) -> str | None:
    """Count what a study does not say as made otherwise."""
    made = study.attributes()
    for name, value in _kept(making.made_on, making.space, making.fixed).items():
        if made.get(name) != value:
            return _OTHERWISE[name]
    of_trials = {
        one.attributes.get("matrices") for one in study.completed() + study.diverged()
    }
    return "on other matrices" if of_trials - {making.matrices} else None


def _kept(made_on: object, space: object, fixed: object) -> dict[str, object]:
    """Return it by the names in the studies on disk: another would refuse them all."""
    from xai_epf.parameters import PROJECT_SEED

    return {
        "made_on": made_on,
        "space": space,
        "fixed": fixed,
        "PROJECT_SEED": PROJECT_SEED,
    }


def opened(
    system: System,
    store: Path,
    family: str,
    seed: int,
    grid: Mapping[str, Sequence[float]] | None,
    making: Making,
) -> "Study":
    """Ask again, of a `grid`, the point of each trial that failed without diverging."""
    from xai_epf.outside import optuna

    study = optuna.created(system, store, family, seed, grid)
    if not study.count():
        kept = _kept(making.made_on, making.space, making.fixed)
        for name, value in kept.items():
            study.keep(name, value)
    why = made_otherwise(study, making)
    if why is not None:
        refuse({store: why})
    if grid is not None:
        study.requeue()
    return study


def refuse(made: Mapping[Path, str]) -> None:
    """`made` is how each study made otherwise was, by its file."""
    from xai_epf import Refusal
    from xai_epf.files import paths

    if not made:
        return
    if len(made) == 1:
        [(store, why)] = made.items()
        raise Refusal(f"the study was made {why}; delete {paths.relative(store)}")
    each = ", ".join(f"{paths.relative(store)} ({why})" for store, why in made.items())
    raise Refusal(f"{len(made)} studies were made otherwise; delete {each}")


def told(trial: "Trial", result: Tried, fingerprints: dict[str, str]) -> bool:
    import math

    from xai_epf.utils import machine

    # These names too are those in the studies on disk.
    attributes = {
        "numbers": plain(result.numbers),
        **{name: plain(value) for name, value in result.stop.items()},
        "load": machine.load(),
        **fingerprints,
    }
    if math.isfinite(result.score):
        trial.tell(attributes, result.score)
        return False
    # Optuna also fails a trial that receives a NaN, but warns of it on the terminal and
    # leaves it the same as an abandoned one.
    trial.diverge(attributes)
    return True
