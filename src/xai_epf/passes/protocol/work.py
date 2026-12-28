"""What is left to do of a pass: its next task, and what each that ends leaves.

A seed of a family is fitted as soon as the search it reads has ended there, while the
other seeds are still being searched.
"""

import datetime as dt
import itertools
from collections.abc import Collection, Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from xai_epf.door import Door
from xai_epf.information_sets import Resolved
from xai_epf.lean import Lean
from xai_epf.passes import folder
from xai_epf.passes.family_record import Configuration, FamilyRecord
from xai_epf.passes.models.families import FAMILIES
from xai_epf.passes.models.family import Stop, Tried
from xai_epf.passes.protocol.fit import Fit
from xai_epf.passes.protocol.plans import Plans
from xai_epf.passes.protocol.pool import Label, Task

if TYPE_CHECKING:
    from xai_epf.passes.protocol.search.trials import Search


class Work:
    """What a pass does, over what its folder and its searches hold as it begins.

    `values` are those the pass is made with, by their names, and `most` how many fits
    of a seed each family can have; `records` and `files`, the fitted models by seed and
    rank, are what the folder holds of each family. As it begins, each family with no
    record gets one, and each seed with no plan whose search has ended, its plan.
    """

    def __init__(
        self,
        door: Door,
        where: Path,
        lean: Lean,
        values: dict[str, Any],
        plans: Plans,
        most: dict[str, int],
        fingerprints: dict[str, str],
        deleted: dict[dt.date, str | list[str]],
        information_set: Resolved,
        search: "Search",
        records: dict[str, FamilyRecord],
        files: Mapping[str, Collection[tuple[int, int]]],
        *,
        continued: bool,
    ) -> None:
        from xai_epf.passes import family_record
        from xai_epf.passes.models.families import in_order
        from xai_epf.passes.protocol.progress import Progress

        self._door, self._where, self._search = door, where, search
        self._fingerprints, self._set_name = fingerprints, information_set.name
        self._seeds, self._explained_days = values["SEEDS"], values["EXPLAINED_DAYS"]
        self._chosen, self._kept, self._searched = plans
        self._busy = in_order({*self._chosen, *self._searched})
        self._records = records
        for family in self._chosen:
            if family not in self._records:
                self._records[family] = family_record.begun(
                    family,
                    lean,
                    fingerprints,
                    values,
                    information_set,
                    deleted,
                )
                self._save(family)
        for family, seed in itertools.product(self._chosen, self._seeds):
            if seed not in self._records[family].planned():
                self._plan(family, seed)
        missing = {
            family: self._records[family].missing(files.get(family, ()))
            for family in self._chosen
        }
        # The configurations planned and not fitted yet, in the order of their ranks.
        self._queue = {
            (family, seed): lacking
            for family, seeds in missing.items()
            for seed, lacking in seeds.items()
        }
        self.progress = Progress(
            f"{'Continuing pass' if continued else 'Pass'} {where.name}",
            {
                family: {seed: self._counts(family, seed, most) for seed in self._seeds}
                for family in self._busy
            },
        )
        for family, seed in itertools.product(self._searched, self._seeds):
            found = search.found(family, seed)
            if found is not None and not found.ranked:
                self._stop(family, seed, found.diverged)

    def _save(self, family: str) -> None:
        self._records[family].write(self._door, folder.record(self._where, family))

    def _plan(self, family: str, seed: int) -> list[Configuration]:
        """Plan a seed of a family, and return its configurations.

        None are, and it is left with no plan, while the search it reads has not ended,
        or where no trial of it has a score.
        """
        searched_as = FAMILIES[family].searched_as
        if searched_as is None:
            planned = [Configuration(0)]
        else:
            from xai_epf.passes.protocol.search.record import configurations

            found = self._search.found(searched_as, seed)
            if found is None or not found.ranked:
                return []
            # Before the plan, which a continued pass does not make again: a stop
            # between the two would leave the pass without the study.
            self._keep_study(searched_as, seed)
            planned = configurations(found.trials, found.ranked, self._kept[family])
        self._records[family].plan(seed, planned)
        self._save(family)
        return planned

    def _keep_study(self, family: str, seed: int) -> None:
        """Copy the study of a search to the pass, the first time it is read."""
        copy = folder.study(self._where, family, seed)
        if not self._door.exists(copy):
            self._door.copy_database(self._search.store(family, seed), copy)

    def _counts(
        self, family: str, seed: int, most: dict[str, int]
    ) -> dict[str, tuple[int, int]]:
        """Return how many tasks of each kind a seed of a family has, and how many done.

        Until it has its plan, its fits are all it can have.
        """
        counts = {}
        if family in self._searched:
            counts["trial"] = self._search.counts(family, seed)
        if family in self._chosen:
            planned = self._records[family].planned().get(seed)
            if planned is None:
                counts["fit"] = most[family], 0
            else:
                lacking = self._queue.get((family, seed), [])
                counts["fit"] = len(planned), len(planned) - len(lacking)
        return counts

    def _stop(self, family: str, seed: int, diverged: int) -> None:
        """Fail a seed whose search ended with no score, all its trials diverged."""
        self.progress.stop(family, seed, f"{_its(diverged)} diverged")

    def tasks(self) -> Iterator[Task[Fit | Tried] | None]:
        """Yield each task as it is asked for, `None` while a trial may give another.

        It is the first ready of the first family that has any: of its seeds in order,
        the trials of each and then its fits.
        """
        while True:
            task = self._next()
            if task is None and not self._search.in_flight():
                return
            yield task

    def _next(self) -> Task[Fit | Tried] | None:
        for family, seed in itertools.product(self._busy, self._seeds):
            task = self._ready(family, seed)
            if task is not None:
                return task
        return None

    def _ready(self, family: str, seed: int) -> Task[Fit | Tried] | None:
        """Return the next task of a seed of a family, or `None` if none is ready."""
        from xai_epf.passes.protocol.fit import fit

        if self.progress.stopped(family, seed):
            return None
        if family in self._searched:
            task = self._search.ask(family, seed)
            if task is not None:
                return task
        queued = self._queue.get((family, seed))
        if not queued:
            return None
        configuration = queued.pop(0)
        return (
            Label(family, seed, "fit", configuration.rank),
            fit,
            (
                family,
                self._where,
                seed,
                configuration.rank,
                configuration.numbers,
                self._explained_days,
                self._fingerprints,
                self._set_name,
            ),
        )

    def returned(self, label: Label, result: Fit | Tried) -> None:
        """Keep what a task gave, and plan each seed that waited for it."""
        if isinstance(result, Fit):
            self._fitted(label, result)
        else:
            self._tried(label, result)

    def _fitted(self, label: Label, result: Fit) -> None:
        from xai_epf import machine

        self._records[label.family].time(
            label.seed,
            label.number,
            result.seconds,
            self._fingerprints["code"],
            result.started,
            machine.load(),
        )
        self._save(label.family)
        if result.stopped is not None:
            self._log(f"{label}: {_told(result.stopped)}")

    def _tried(self, label: Label, result: Tried) -> None:
        family, seed = label.family, label.seed
        if self._search.returned(family, seed, label.number, result):
            self._log(f"{label} diverged: {result.score}")
        found = self._search.found(family, seed)
        if found is None:
            return
        self._log(f"{family} seed {seed}: search finished with {_its(found.trials)}")
        if not found.ranked:
            self._stop(family, seed, found.diverged)
            return
        for other in self._chosen:
            if (
                FAMILIES[other].searched_as == family
                and seed not in self._records[other].planned()
            ):
                planned = self._plan(other, seed)
                self.progress.plan(other, seed, len(planned))
                self._queue[other, seed] = planned

    def _log(self, line: str) -> None:
        self._door.append(folder.workers_log(self._where), [line])

    def failed(self, label: Label) -> None:
        """Give back to its search a trial that gave nothing; a fit leaves nothing."""
        if label.kind == "trial":
            self._search.failed(label.family, label.seed, label.number)


def _its(trials: int) -> str:
    return "its trial" if trials == 1 else f"its {trials} trials"


def _told(stop: Stop) -> str:
    """Return the line of how a fit stopped."""
    from xai_epf.wording import counted

    if stop.best is None:
        made = counted(stop.made, stop.unit, f"{stop.unit}s")
        reached = f"at most {made} in one of the hours"
    else:
        reached = f"{stop.made} {stop.unit}s, the best at {stop.best}"
    return f"{reached}; stopped by the {stop.reason}"
