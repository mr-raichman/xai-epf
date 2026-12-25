"""The hyperparameter search and the study it keeps in a file: Optuna.

A study is the trials of one family on one seed. Its answers are numbers, texts and
trials as plain answers, never an object of Optuna.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, overload, override

import optuna

from xai_epf.door import Door
from xai_epf.shared.ended_trial import EndedTrial


def quiet() -> None:
    """Silence Optuna's own lines, which each study that is created would write."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)


def created(
    door: Door,
    store: Path,
    family: str,
    seed: int,
    grid: Mapping[str, Sequence[float]] | None,
) -> "Study":
    """Return the study of `family` on `seed` kept in the file `store`, made if absent.

    `grid` is the points to try, `{name: values}`, each given once to a trial in an
    order of its own, or `None` where the trials are drawn by TPE: from the study's
    trials, so that one that continues does not propose again the first ones. The
    arguments of TPE are the defaults of Optuna 2.10.0, with which Marcjasz et al.
    (2023) searched; the rest of it is that of the Optuna of the day.
    """
    from xai_epf.shared.seeded import seeded

    door.mkdir(store.parent)
    study = optuna.create_study(
        study_name=_name(family, seed),
        direction="minimize",
        storage=_storage(store),
        load_if_exists=True,
    )
    # Optuna writes the file by itself, and not through the door.
    door.end_moment()
    if grid is not None:
        study.sampler = _Grid(
            {name: list(values) for name, values in grid.items()},
            seed=seeded("sampler", family, seed),
        )
    else:
        study.sampler = optuna.samplers.TPESampler(
            seed=seeded("sampler", family, seed, len(study.trials)),
            multivariate=False,
            constant_liar=False,
        )
    return Study(study)


def loaded(store: Path, family: str, seed: int) -> "Study":
    """Return the study of `family` on `seed` the file `store` must already hold."""
    return Study(
        optuna.load_study(study_name=_name(family, seed), storage=_storage(store))
    )


class _Grid(optuna.samplers.GridSampler):
    """The grid of Optuna, which does not stop the study when its last point is given.

    It would with `study.stop`, which fails outside `optimize`, and the parent asks and
    tells each trial outside `optimize`.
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
    """Return the name of the study of a family on a seed."""
    return f"{family}_seed_{seed}"


def _storage(store: Path) -> str:
    """Return the address Optuna has of the file `store`."""
    # The path with `/`, which the URL of SQLite takes on Windows too.
    return f"sqlite:///{store.as_posix()}"


@dataclass(eq=False)
class Study:
    """The trials of a family on a seed, kept in a file: asked, told and read."""

    _study: optuna.Study

    def count(self) -> int:
        """Return how many trials the study has, of every state."""
        return len(self._study.trials)

    def attributes(self) -> dict[str, Any]:
        """Return what the study keeps of itself, `{name: value}`."""
        return dict(self._study.user_attrs)

    def keep(self, name: str, value: object) -> None:
        """Keep `value` in the study as `name`."""
        self._study.set_user_attr(name, value)

    def completed(self) -> list[EndedTrial]:
        """Return the trials that ended with a score, in the order asked."""
        return [
            EndedTrial(one.number, one.value, dict(one.user_attrs))
            for one in self._study.trials
            if one.state == optuna.trial.TrialState.COMPLETE
        ]

    def diverged(self) -> list[EndedTrial]:
        """Return the trials that ended by `diverge`."""
        return [
            EndedTrial(one.number, one.value, dict(one.user_attrs))
            for one in self._study.trials
            if one.user_attrs.get("diverged")
        ]

    def ask(self) -> "Trial":
        """Return a new trial of the study, to be ended by its `tell` or another way."""
        return Trial(self._study, self._study.ask())

    def requeue(self) -> None:
        """Ask again the point of each failed trial that did not diverge.

        Only that of a point no other trial has, ended, diverged or queued.
        """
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
    """A trial asked and not ended: it draws its numbers, and ends one of three ways.

    Told its score, diverged, or abandoned.
    """

    _study: optuna.Study
    _trial: optuna.Trial

    @property
    def number(self) -> int:
        """Return the number of the trial in its study."""
        return self._trial.number

    def integer(self, name: str, low: int, high: int) -> int:
        """Return the whole number of `name` the trial takes, from `low` to `high`."""
        return self._trial.suggest_int(name, low, high)

    def real(self, name: str, low: float, high: float, *, log: bool) -> float:
        """Return the number of `name` the trial takes, from `low` to `high`.

        With `log`, it is drawn on the scale of its logarithm.
        """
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
        """Return the one of `choices` the trial takes as `name`."""
        return self._trial.suggest_categorical(name, choices)

    def tell(self, attributes: dict[str, Any], score: float) -> None:
        """Keep `attributes` in the trial, `{name: value}`, and end it with `score`."""
        self._keep(attributes)
        self._study.tell(self._trial, score)

    def abandon(self) -> None:
        """End the trial failed, its point asked again by the study's `requeue`."""
        self._study.tell(self._trial, state=optuna.trial.TrialState.FAIL)

    def diverge(self, attributes: dict[str, Any]) -> None:
        """Keep `attributes` in the trial, and end it failed and marked as diverged.

        Its point is never asked again.
        """
        self._keep(attributes | {"diverged": True})
        self._study.tell(self._trial, state=optuna.trial.TrialState.FAIL)

    def _keep(self, attributes: dict[str, Any]) -> None:
        for name, value in attributes.items():
            self._trial.set_user_attr(name, value)
