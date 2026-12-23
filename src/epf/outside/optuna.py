"""The hyperparameter search and the study it keeps in a file: Optuna.

A study is the trials of one family on one seed. Its answers are numbers, texts and
trials as plain answers, never an object of Optuna.
"""

from pathlib import Path
from typing import Any, NamedTuple, override

import optuna

from epf.door import Door


class _Done(NamedTuple):
    """A trial of a study that ended: its number, its score and what it kept.

    `score` is none where it failed, and `attributes` what was kept of it by `tell` and
    `diverge`.
    """

    number: int
    score: float | None
    attributes: dict


def quiet():
    """Silence Optuna's own lines, which each study that is created would write."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)


def created(door: Door, store: Path, family, seed, grid):
    """Return the study of `family` on `seed` kept in the file `store`, made if absent.

    `grid` is the points to try, `{name: values}`, each given once to a trial in an
    order of its own, or `None` where the trials are drawn by TPE: from the study's
    trials, so that one that continues does not propose again the first ones. The
    arguments of TPE are the defaults of Optuna 2.10.0, with which Marcjasz et al.
    (2023) searched; the rest of it is that of the Optuna of the day.
    """
    from epf.shared.seeded import seeded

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
    return _Study(study)


def loaded(store: Path, family, seed):
    """Return the study of `family` on `seed` the file `store` must already hold."""
    return _Study(
        optuna.load_study(study_name=_name(family, seed), storage=_storage(store))
    )


class _Grid(optuna.samplers.GridSampler):
    """The grid of Optuna, which does not stop the study when its last point is given.

    It would with `study.stop`, which fails outside `optimize`, and the parent asks and
    tells each trial outside `optimize`.
    """

    @override
    def after_trial(self, study, trial, state, values):
        pass


def _name(family, seed):
    """Return the name of the study of a family on a seed."""
    return f"{family}_seed_{seed}"


def _storage(store: Path):
    """Return the address Optuna has of the file `store`."""
    # The path with `/`, which the URL of SQLite takes on Windows too.
    return f"sqlite:///{store.as_posix()}"


class _Study:
    """The trials of a family on a seed, kept in a file: asked, told and read."""

    def __init__(self, study):
        self._study = study

    def count(self):
        """Return how many trials the study has, of every state."""
        return len(self._study.trials)

    def attributes(self):
        """Return what the study keeps of itself, `{name: value}`."""
        return dict(self._study.user_attrs)

    def keep(self, name, value):
        """Keep `value` in the study as `name`."""
        self._study.set_user_attr(name, value)

    def completed(self):
        """Return the trials that ended with a score, as `_Done`, in the order asked."""
        return [
            _Done(one.number, one.value, dict(one.user_attrs))
            for one in self._study.trials
            if one.state == optuna.trial.TrialState.COMPLETE
        ]

    def diverged(self):
        """Return the trials that ended by `diverge`, as `_Done`."""
        return [
            _Done(one.number, one.value, dict(one.user_attrs))
            for one in self._study.trials
            if one.user_attrs.get("diverged")
        ]

    def ask(self):
        """Return a new trial of the study, to be ended by its `tell` or another way."""
        return _Trial(self._study, self._study.ask())

    def requeue(self):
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


class _Trial:
    """A trial asked and not ended: it draws its numbers, and ends one of three ways.

    Told its score, diverged, or abandoned.
    """

    def __init__(self, study, trial):
        self._study, self._trial = study, trial

    @property
    def number(self):
        """Return the number of the trial in its study."""
        return self._trial.number

    def integer(self, name, low, high):
        """Return the whole number of `name` the trial takes, from `low` to `high`."""
        return self._trial.suggest_int(name, low, high)

    def real(self, name: str, low: float, high: float, *, log: bool) -> float:
        """Return the number of `name` the trial takes, from `low` to `high`.

        With `log`, it is drawn on the scale of its logarithm.
        """
        return self._trial.suggest_float(name, low, high, log=log)

    def categorical(self, name, choices):
        """Return the one of `choices` the trial takes as `name`."""
        return self._trial.suggest_categorical(name, choices)

    def tell(self, attributes, score):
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

    def _keep(self, attributes):
        for name, value in attributes.items():
            self._trial.set_user_attr(name, value)
