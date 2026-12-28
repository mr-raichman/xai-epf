"""The record of a finished search, and the configurations a pass takes of it.

It holds all the trials of a seed that have a score, from the best, their numbers as a
fit takes them.
"""

from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from xai_epf.door import Door
from xai_epf.lean import Lean
from xai_epf.passes.family_record import Configuration

if TYPE_CHECKING:
    from xai_epf.outside.optuna import EndedTrial, Study


class Found(NamedTuple):
    """What a search with all its `trials` found, those that `diverged` among them.

    `ranked` are the others, from the best.
    """

    trials: int
    diverged: int
    ranked: "list[EndedTrial]"


def found(study: "Study") -> Found:
    ranked = sorted(study.completed(), key=lambda one: one.score)
    diverged = len(study.diverged())
    return Found(len(ranked) + diverged, diverged, ranked)


def write(
    door: Door,
    path: Path,
    kept: dict[str, Any],
    trials: int,
    ranked: "list[EndedTrial]",
    family: str,
    seed: int,
    lean: Lean,
) -> None:
    """Write the record of a search of `trials`, those with a score `ranked`.

    `kept` is what its study says it was made on.
    """
    from xai_epf import records

    records.write(
        door,
        path,
        {
            "family": family,
            "lean": lean,
            "seed": seed,
            "trials": trials,
            "made_on": kept["made_on"],
            "space": kept["space"],
            "fixed": kept["fixed"],
            "PROJECT_SEED": kept["PROJECT_SEED"],
            "ranked": [_written(one) for one in ranked],
        },
    )


def _written(trial: "EndedTrial") -> dict[str, Any]:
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


def configurations(
    trials: int, ranked: "list[EndedTrial]", kept: int
) -> list[Configuration]:
    """Return the `kept` best different configurations of a search of `trials`.

    From the best, as the trials with a score are `ranked`.
    """
    scores = [one.score for one in ranked]
    # Another point that scores to the last digit like one before it is the same model,
    # as 900 leaves that the rows per leaf leave at 200.
    different = [
        one for place, one in enumerate(ranked) if one.score not in scores[:place]
    ]
    return [
        Configuration(rank, one.attributes["numbers"], one.score, one.number, trials)
        for rank, one in enumerate(different[:kept])
    ]
