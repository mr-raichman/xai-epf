"""How hyperparameters are searched, and the study kept of it in a file: Optuna.

A study is the trials of one family on one seed. What it hands up is the project's own,
never an object of Optuna.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple, overload, override

import optuna

from xai_epf.system import System


def quiet() -> None:
    """Optuna would write a line for each study created."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)


def created(
    system: System,
    store: Path,
    family: str,
    seed: int,
    grid: Mapping[str, Sequence[float]] | None,
) -> "Study":
    """Give each point of `grid` once, shuffled; without it, draw them by TPE."""
    from xai_epf.seeds import seeded

    system.mkdir(store.parent)
    study = optuna.create_study(
        study_name=_name(family, seed),
        direction="minimize",
        storage=_storage(store),
        load_if_exists=True,
    )
    # Optuna writes the file by itself, and not through the system handed.
    system.end_moment()
    if grid is not None:
        study.sampler = _Grid(
            {name: list(values) for name, values in grid.items()},
            seed=seeded("sampler", family, seed),
        )
    else:
        study.sampler = optuna.samplers.TPESampler(
            # By its trials, so that a study that continues does not propose the first
            # ones again.
            seed=seeded("sampler", family, seed, len(study.trials)),
            # The defaults of Optuna 2.10.0, with which Marcjasz et al. (2023) searched;
            # the rest is as in the Optuna of the day.
            multivariate=False,
            constant_liar=False,
        )
    return Study(study)


def loaded(system: System, store: Path, family: str, seed: int) -> "Study":
    from xai_epf.files import unreadable

    with unreadable.refused(store, "delete it, and the next pass searches again"):
        # Optuna reads a page as it needs it, and a damaged one would fail a pass
        # halfway.
        if not system.is_whole_database(store):
            raise ValueError("a damaged file")
        try:
            study = optuna.load_study(
                study_name=_name(family, seed), storage=_storage(store)
            )
        except KeyError as error:
            raise ValueError("no such study") from error
    return Study(study)


class _Grid(optuna.samplers.GridSampler):
    """Optuna's grid, which does not stop the study when its last point is given.

    It would with `study.stop`, which fails outside `optimize`, where each trial is
    asked and told.
    """

    @override
    def after_trial(
        self,
        study: optuna.Study,
        trial: optuna.trial.FrozenTrial,
        state: optuna.trial.TrialState,
        values: Sequence[float] | None,
    ) -> None:
        pass


def _name(family: str, seed: int) -> str:
    return f"{family}_seed_{seed}"


def _storage(store: Path) -> str:
    # The path with `/`, which the URL of SQLite takes on Windows too.
    return f"sqlite:///{store.as_posix()}"


class EndedTrial(NamedTuple):
    """`score` is `None` where the trial diverged."""

    number: int
    score: float | None
    attributes: dict[str, Any]


@dataclass(eq=False)
class Study:
    _study: optuna.Study

    def count(self) -> int:
        """Count the failed ones too."""
        return len(self._study.trials)

    def attributes(self) -> dict[str, Any]:
        return dict(self._study.user_attrs)

    def keep(self, name: str, value: object) -> None:
        self._study.set_user_attr(name, value)

    def completed(self) -> list[EndedTrial]:
        """In the order they were asked."""
        return [
            EndedTrial(one.number, one.value, dict(one.user_attrs))
            for one in self._study.trials
            if one.state == optuna.trial.TrialState.COMPLETE
        ]

    def diverged(self) -> list[EndedTrial]:
        return [
            EndedTrial(one.number, one.value, dict(one.user_attrs))
            for one in self._study.trials
            if one.user_attrs.get("diverged")
        ]

    def ask(self) -> "Trial":
        return Trial(self._study, self._study.ask())

    def requeue(self) -> None:
        """Ask again each lost point that no other trial holds."""
        # The grid of Optuna takes the point of a failed trial as visited: a search that
        # continues would not do it again, and would do another twice.
        study = self._study
        lost = [
            one
            for one in study.trials
            if one.state == optuna.trial.TrialState.FAIL
            and not one.user_attrs.get("diverged")
        ]
        numbers = {one.number for one in lost}
        # A queued trial carries its point in `fixed_params`, and none in `params`. One
        # that runs is of a pass that stopped, and nobody will end it.
        held = [
            one.system_attrs.get("fixed_params", one.params)
            for one in study.trials
            if one.number not in numbers
            and one.state != optuna.trial.TrialState.RUNNING
        ]
        for one in lost:
            if one.params not in held:
                study.enqueue_trial(one.params)
                held.append(one.params)


@dataclass(eq=False)
class Trial:
    _study: optuna.Study
    _trial: optuna.Trial

    @property
    def number(self) -> int:
        return self._trial.number

    def integer(self, name: str, low: int, high: int) -> int:
        return self._trial.suggest_int(name, low, high)

    def real(self, name: str, low: float, high: float, *, log: bool) -> float:
        return self._trial.suggest_float(name, low, high, log=log)

    @overload
    def categorical(self, name: str, choices: Sequence[int]) -> int: ...
    @overload
    def categorical(self, name: str, choices: Sequence[float]) -> float: ...
    @overload
    def categorical(self, name: str, choices: Sequence[str]) -> str: ...
    def categorical(
        self, name: str, choices: Sequence[float] | Sequence[str]
    ) -> float | str | None:
        return self._trial.suggest_categorical(name, choices)

    def tell(self, attributes: dict[str, Any], score: float) -> None:
        self._keep(attributes)
        self._study.tell(self._trial, score)

    def abandon(self) -> None:
        """Its point is still to be asked again."""
        self._study.tell(self._trial, state=optuna.trial.TrialState.FAIL)

    def diverge(self, attributes: dict[str, Any]) -> None:
        """Its point is never asked again."""
        self._keep(attributes | {"diverged": True})
        self._study.tell(self._trial, state=optuna.trial.TrialState.FAIL)

    def _keep(self, attributes: dict[str, Any]) -> None:
        for name, value in attributes.items():
            self._trial.set_user_attr(name, value)
