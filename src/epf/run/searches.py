"""What a search's study keeps, of the search and of each of its trials, by their names.

Of the search, what it was made on, the information set, the matrix's columns, the
split and the days a seed deals to each part, its space, its fixed numbers and its
`PROJECT_SEED`: a search goes on over other code or other libraries, and never over
other matrices, other rows, another space, other fixed numbers or another
`PROJECT_SEED`. Of each trial, its numbers, where its fit stopped, the machine's load
and the fingerprints of what made it. Once a seed has all its trials, its record holds
them all, from the best, in the form a fit takes them.
"""

from pathlib import Path
from typing import TYPE_CHECKING, Any

from epf.door import Door
from epf.parameters import PROJECT_SEED, Lean
from epf.shared import writable
from epf.shared.ended_trial import EndedTrial

if TYPE_CHECKING:
    from epf.outside.optuna import Study, Trial


def _dealt(seed, built):
    """Return the SHA-256 of the days a seed splits into each part, in ISO.

    The parts are the training, the validation and the test of the partition of the
    matrices `built`.
    """
    from epf.outside import hashlib, json
    from epf.run import partition

    parts = partition.partition(built, seed)
    return hashlib.hexdigest(
        [json.encoded([days.strftime("%Y-%m-%d").tolist() for days in parts])]
    )


def _made_on(columns, built, seed):
    """Return the rows of a seed's search.

    They are the information set of the matrices `built`, the columns of the matrix,
    `columns`, the partition, without its deleted days, and the days the seed splits in
    it.
    """
    from epf.parameters import DEVELOPMENT, SHARES
    from epf.shared.information_sets.information import recorded

    information_set = built.information
    return writable.plain(
        {
            "information": recorded(
                information_set.name, information_set.series, information_set.reference
            ),
            "columns": list(columns),
            "period": DEVELOPMENT,
            "deleted": list(built.deleted),
            "shares": SHARES,
            "gap": information_set.gap,
            # The days themselves: another derivation, or another version of NumPy,
            # would split others with the same seed.
            "split": _dealt(seed, built),
        }
    )


def made_otherwise(study, columns, built, seed, searcher, matrices) -> str | None:
    """Return in what the study of a seed was made differently, or `None` if it was not.

    `columns` are the columns of the matrix searched on, `built` the current matrices,
    `searcher` the current `Searcher`, with the space and the fixed numbers, and
    `matrices` the fingerprint of the current matrices. Different means on other rows,
    another space or other fixed numbers, with another `PROJECT_SEED` or with some trial
    of other matrices: its trials could not be compared with the current ones. A study
    that does not say its `PROJECT_SEED`, its space or its fixed numbers was made with
    others.
    """
    made = study.attributes()
    if made.get("made_on") != _made_on(columns, built, seed):
        return "on other rows"
    if made.get("space") != writable.plain(searcher.space):
        return "on another space"
    if made.get("fixed") != writable.plain(searcher.fixed):
        return "with other fixed numbers"
    if made.get("PROJECT_SEED") != PROJECT_SEED:
        return "with another PROJECT_SEED"
    found = {
        one.attributes.get("matrices") for one in study.completed() + study.diverged()
    }
    if found - {matrices}:
        return "on other matrices"
    return None


def opened(door: Door, store: Path, family, searcher, seed, columns, built, matrices):
    """Return the study of a family in a seed, and create it if it is not there yet.

    `searcher` is the `Searcher` of the family's model, `columns` the columns of the
    matrix searched on, `built` the current matrices and `matrices` their fingerprint.
    It refuses a study made otherwise, as `made_otherwise` says. Of a grid, it puts back
    in the queue the point of each trial failed without diverging.
    """
    from epf import Refusal
    from epf.outside import optuna
    from epf.shared import paths

    study = optuna.created(door, store, family, seed, searcher.grid)
    if not study.count():
        study.keep("made_on", _made_on(columns, built, seed))
        study.keep("space", writable.plain(searcher.space))
        study.keep("fixed", writable.plain(searcher.fixed))
        study.keep("PROJECT_SEED", PROJECT_SEED)
    why = made_otherwise(study, columns, built, seed, searcher, matrices)
    if why:
        raise Refusal(f"the study was made {why}; delete {paths.relative(store)}")
    if searcher.grid is not None:
        study.requeue()
    return study


def told(
    trial: "Trial",
    numbers: dict[str, Any],
    score: float,
    stop: dict[str, Any],
    fingerprints: dict[str, str],
) -> bool:
    """Save in its study the result of a trial and mark it as finished.

    It saves there the numbers, where the fit stopped, `stop`, each value by its name,
    the machine's load and the fingerprints, `fingerprints`, of the code, of the
    dataset, of the matrices and of the libraries that make it. A trial without a finite
    score has diverged: it marks it as failed, flagged, and says whether it has done so.
    """
    import math

    from epf.outside import os

    attributes = {
        "numbers": writable.plain(numbers),
        **{name: writable.plain(value) for name, value in stop.items()},
        # The load when the trial returns.
        "load": os.machine_load(),
        **fingerprints,
    }
    if math.isfinite(score):
        trial.tell(attributes, score)
        return False
    # Optuna also fails a trial that receives a NaN, but warns of it above the block and
    # leaves it the same as an abandoned one.
    trial.diverge(attributes)
    return True


def record(study: "Study", family: str, seed: int, lean: Lean) -> dict[str, Any]:
    """Return the record of a finished search, with all its trials, from the best.

    Its `trials` also count those that have diverged, as the search does.
    """
    done = sorted(study.completed(), key=lambda one: one.score)
    kept = study.attributes()
    return {
        "family": family,
        "lean": lean,
        "seed": seed,
        "trials": len(done) + len(study.diverged()),
        "made_on": kept["made_on"],
        "space": kept["space"],
        "fixed": kept["fixed"],
        "PROJECT_SEED": kept["PROJECT_SEED"],
        "ranked": [_ranked(one) for one in done],
    }


def _ranked(trial: EndedTrial) -> dict[str, Any]:
    """Return what the record of a search says of one of its trials."""
    kept = trial.attributes
    return {
        "numbers": kept["numbers"],
        "score": trial.score,
        "trial": trial.number,
        "code": kept["code"],
        "dataset": kept["dataset"],
        "matrices": kept["matrices"],
        "environment": kept["environment"],
    }
