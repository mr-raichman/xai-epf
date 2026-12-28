"""The record of a family in a pass: how it was planned, and each fit it has.

What a stored one lacks is told as absent.
"""

import datetime as dt
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

from xai_epf import records
from xai_epf.door import Door
from xai_epf.information_sets import Resolved
from xai_epf.lean import Lean

# What a pass is told apart by, each by its fingerprint.
_FINGERPRINTS = ("code", "dataset", "matrices", "environment")


class Configuration(NamedTuple):
    """One fitted at a seed, by its rank among those, 0 the best.

    One of a search has its numbers and its score, with the number of the trial that
    drew it and how many trials the search made.
    """

    rank: int
    numbers: dict[str, Any] | None = None
    score: float | None = None
    trial: int | None = None
    trials: int | None = None


@dataclass(eq=False)
class FamilyRecord:
    # As its file holds it, or will: a key of another code's is kept.
    _record: dict[str, Any]

    @property
    def lean(self) -> Lean | None:
        """Return the variant of the pass, None of a record that does not say it."""
        return self._record.get("lean")

    @property
    def fingerprints(self) -> dict[str, str | None]:
        return {name: self._record.get(name) for name in _FINGERPRINTS}

    @property
    def interpreted(self) -> bool:
        return self._record.get("interpreted", False)

    @property
    def benchmark(self) -> bool:
        return self._record.get("benchmark", False)

    @property
    def ljung_box_tested(self) -> bool:
        return self._record.get("ljung_box_tested", False)

    @property
    def selection(self) -> bool:
        return self._record.get("selection", False)

    @property
    def denominator(self) -> str | None:
        return self._record.get("denominator")

    @property
    def counter(self) -> str | None:
        return self._record.get("counter")

    @property
    def gap(self) -> int:
        """Return the days left out of the training beside each held-out week."""
        return self._record["gap"]

    def planned(self) -> dict[int, list[Configuration]]:
        """Return the configurations of each seed that has its plan."""
        return {
            int(seed): [_configuration(one) for one in planned]
            for seed, planned in self._record["configurations"].items()
        }

    def plan(self, seed: int, configurations: list[Configuration]) -> None:
        """Keep the plan of a seed, which no longer changes."""
        self._record["configurations"] = _ordered(
            self._record["configurations"]
            | {str(seed): [_written(one) for one in configurations]}
        )

    def time(
        self,
        seed: int,
        rank: int,
        seconds: float,
        code: str,
        started: str,
        load: tuple[float, float, float] | None,
    ) -> None:
        """Keep the time a fit took, with what tells whether to believe it.

        The fingerprint of the code that made it, when it began, and the machine's load
        when it returned.
        """
        for name, value in (
            ("seconds", round(seconds, 1)),
            ("codes", code),
            ("started", started),
            ("load", load),
        ):
            seeds = self._record.get(name, {})
            ranks = _ordered(seeds.get(str(seed), {}) | {str(rank): value})
            self._record[name] = _ordered(seeds | {str(seed): ranks})

    def missing(
        self, files: Collection[tuple[int, int]]
    ) -> dict[int, list[Configuration]]:
        """Return the configurations planned and not fitted, of each seed with any.

        `files` are the fitted models there are, by seed and rank.
        """
        timed = self._record["seconds"]
        absent = {
            seed: [
                one
                for one in planned
                # The fit's own process writes its file, and the parent its seconds once
                # it returns: a stop between the two leaves a fit not told of here.
                if (seed, one.rank) not in files
                or str(one.rank) not in timed.get(str(seed), {})
            ]
            for seed, planned in self.planned().items()
        }
        return {seed: lacking for seed, lacking in absent.items() if lacking}

    def complete(self, files: Collection[tuple[int, int]]) -> bool:
        """Say whether every seed of the pass has its plan, and no fit is missing.

        A record that does not say the seeds of its pass is not complete.
        """
        if "settings" not in self._record:
            return False
        planned = {int(seed) for seed in self._record["configurations"]}
        seeds = set(self._record["settings"]["SEEDS"])
        return planned >= seeds and not self.missing(files)

    def write(self, door: Door, path: Path) -> None:
        records.write(door, path, self._record)


def begun(
    family: str,
    lean: Lean,
    fingerprints: dict[str, str],
    values: dict[str, Any],
    information_set: Resolved,
    deleted: dict[dt.date, str | list[str]],
) -> FamilyRecord:
    """Return the record of a family with no plan and no fit yet.

    `values` are those the pass is made with, by their names.
    """
    from xai_epf.information_sets import described
    from xai_epf.passes.models.families import FAMILIES

    declared = FAMILIES[family]
    of_some = {
        "denominator": declared.denominator,
        "selection": declared.selection,
        "counter": declared.counter,
    }
    return FamilyRecord(
        {
            "family": family,
            "lean": lean,
            **{name: fingerprints[name] for name in _FINGERPRINTS},
            "fixed": declared.fixed,
            "ljung_box_tested": declared.ljung_box_tested,
            "interpreted": declared.interpreted,
            "benchmark": declared.benchmark,
            **{name: value for name, value in of_some.items() if value},
            "configurations": {},
            "seconds": {},
            "codes": {},
            "started": {},
            "load": {},
            "information": described(
                information_set.name, information_set.series, information_set.reference
            ),
            "gap": information_set.gap,
            "deleted": deleted,
            # The trials are the search's, and each configuration carries them.
            "settings": {
                name: value for name, value in values.items() if name != "TRIALS"
            },
        }
    )


def read(door: Door, path: Path) -> FamilyRecord:
    from xai_epf.commands import CONTINUE

    kept = {"configurations": dict, "seconds": dict}
    mend = (
        f"delete it and continue the pass with {CONTINUE}, which fits the family again"
    )
    return FamilyRecord(records.read(door, path, kept, mend))


def _configuration(written: dict[str, Any]) -> Configuration:
    return Configuration(
        written["rank"],
        written.get("numbers"),
        written.get("score"),
        written.get("trial"),
        written.get("trials"),
    )


def _written(configuration: Configuration) -> dict[str, Any]:
    fields = {
        "rank": configuration.rank,
        "numbers": configuration.numbers,
        "score": configuration.score,
        "trial": configuration.trial,
        "trials": configuration.trials,
    }
    return {name: value for name, value in fields.items() if value is not None}


def _ordered[Value](by_number: dict[str, Value]) -> dict[str, Value]:
    """Return what is kept by seed or by rank, written as text, in their order."""
    return dict(sorted(by_number.items(), key=lambda item: int(item[0])))
