"""How far a family of a pass got, as its record and its files say it.

Its plan, the fits it misses and whether it is complete.
"""

from pathlib import Path
from typing import Any


def recorded(record: dict[str, Any]) -> dict[int, list[dict[str, Any]]]:
    """Return the plan of a family's `record`, the configurations of each seed."""
    # JSON writes the keys as text.
    return {int(seed): planned for seed, planned in record["configurations"].items()}


def missing(
    record: dict[str, Any], files: dict[tuple[int, int], Path]
) -> dict[int, list[dict[str, Any]]]:
    """Return the seeds that lack some fit.

    Each one, with the configurations of the family's `record` that do not have their
    file among `files`, by seed and rank, or have it without their seconds in the
    record.
    """
    timed = record["seconds"]
    absent = {
        seed: [
            one
            for one in planned
            # The file is saved in the fit's process, and the seconds in the parent when
            # it returns: a Ctrl+C between the two left a fit that was not made again.
            if (seed, one["rank"]) not in files
            or str(one["rank"]) not in timed.get(str(seed), {})
        ]
        for seed, planned in recorded(record).items()
    }
    return {seed: lacking for seed, lacking in absent.items() if lacking}


def complete(record: dict[str, Any] | None, files: dict[tuple[int, int], Path]) -> bool:
    """Say whether a family has a plan for each seed and no fit it lacks.

    A fit is lacking as `missing` says. A `record` without `settings` is of different
    code, and does not say so.
    """
    if record is None or "settings" not in record:
        return False
    planned = {int(seed) for seed in record["configurations"]}
    return planned >= set(record["settings"]["SEEDS"]) and not missing(record, files)
