"""Which trial of a family is asked next, and what each that ends gives its search."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from xai_epf.door import Door
from xai_epf.lean import Lean
from xai_epf.outside.optuna import Study, Trial
from xai_epf.passes.models.families import SEARCHERS
from xai_epf.passes.models.family import Tried
from xai_epf.passes.protocol.pool import Task
from xai_epf.passes.protocol.search import files, study
from xai_epf.passes.protocol.search.record import Found
from xai_epf.passes.protocol.search.study import Making


@dataclass(eq=False)
class _SeedSearch:
    """The search of a family at a seed.

    `ended` is how many trials it has, `running` those a task has and has not returned,
    by their number, and `asked` those of a wave no task has yet, each with its numbers.
    """

    study: Study
    ended: int
    running: dict[int, Trial] = field(default_factory=dict)
    asked: list[tuple[Trial, dict[str, Any]]] = field(default_factory=list)
    found: Found | None = None


class Search:
    """The search of each family a pass searches, at each of its seeds.

    `trials` is how many each family makes at a seed, and `makings` what the study of
    each family and seed is made on. A study made otherwise is refused before the record
    of any is written.
    """

    def __init__(
        self,
        door: Door,
        lean: Lean,
        trials: dict[str, int],
        makings: dict[tuple[str, int], Making],
        fingerprints: dict[str, str],
        set_name: str,
    ) -> None:
        from xai_epf.outside import optuna

        # In the parent, each study it creates would be a line of Optuna's above the
        # block.
        optuna.quiet()
        self._door, self._lean, self._trials = door, lean, trials
        self._fingerprints, self._set_name = fingerprints, set_name
        self._searches = {
            (family, seed): self._opened(family, seed, making)
            for (family, seed), making in makings.items()
        }
        for family, seed in makings:
            self._finish(family, seed)

    def _opened(self, family: str, seed: int, making: Making) -> _SeedSearch:
        opened = study.opened(
            self._door,
            self.store(family, seed),
            family,
            seed,
            SEARCHERS[family].grid,
            making,
        )
        # A trial that diverges counts, as in the search of Marcjasz et al. (2023),
        # where Optuna's `optimize` counts it among its own, and no other is asked in
        # its place.
        return _SeedSearch(opened, len(opened.completed()) + len(opened.diverged()))

    def _finish(self, family: str, seed: int) -> None:
        """Keep and write what a search found, if it has all its trials."""
        from xai_epf.passes.protocol.search import record

        search = self._searches[family, seed]
        if search.ended < self._trials[family]:
            return
        found = search.found = record.found(search.study)
        record.write(
            self._door,
            files.record(self._lean, self._set_name, family, seed),
            search.study.attributes(),
            found.trials,
            found.ranked,
            family,
            seed,
            self._lean,
        )

    def ask(self, family: str, seed: int) -> Task[Tried] | None:
        """Return the next trial of a family at a seed, or `None` if none is ready.

        A wave is asked whole, once the one before has returned whole, and its trials
        are given one by one.
        """
        from xai_epf.passes.protocol.pool import Label
        from xai_epf.passes.protocol.search.trial import trial

        searcher, search = SEARCHERS[family], self._searches[family, seed]
        if not search.asked:
            left = self._trials[family] - search.ended - len(search.running)
            if left <= 0 or (search.running and searcher.per_wave > 1):
                return None
            for _ in range(min(searcher.per_wave, left)):
                asked = search.study.ask()
                search.asked.append((asked, searcher.drawn(asked)))
        given, drawn = search.asked.pop(0)
        search.running[given.number] = given
        return (
            Label(family, seed, "trial", given.number),
            trial,
            (family, seed, drawn, self._fingerprints, self._set_name),
        )

    def in_flight(self) -> bool:
        """Say whether a trial that was given has not returned yet.

        One of a wave that was not given does not count: that of a seed that failed is
        never given, and the pass would not end.
        """
        return any(search.running for search in self._searches.values())

    def returned(self, family: str, seed: int, number: int, result: Tried) -> bool:
        """Keep what a trial gave, and say whether it diverged."""
        search = self._searches[family, seed]
        diverged = study.told(search.running.pop(number), result, self._fingerprints)
        search.ended += 1
        self._finish(family, seed)
        return diverged

    def failed(self, family: str, seed: int, number: int) -> None:
        """End a trial that gave nothing, its point still to be asked."""
        self._searches[family, seed].running.pop(number).abandon()

    def found(self, family: str, seed: int) -> Found | None:
        """Return what a search found, or `None` until it has all its trials."""
        return self._searches[family, seed].found

    def counts(self, family: str, seed: int) -> tuple[int, int]:
        """Return how many trials a search makes, and how many of them it has."""
        trials = self._trials[family]
        return trials, min(self._searches[family, seed].ended, trials)

    def store(self, family: str, seed: int) -> Path:
        """Return the file of a study."""
        return files.study(self._lean, self._set_name, family, seed)
