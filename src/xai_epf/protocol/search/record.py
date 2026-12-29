"""The record of a finished search, and the configurations a pass takes of it.

It holds the trials that have a score, their numbers as a fit takes them.
"""

from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from xai_epf.lean import Lean
from xai_epf.passes.family_record import Configuration
from xai_epf.system import System

if TYPE_CHECKING:
    from xai_epf.outside.optuna import EndedTrial, Study


class Found(NamedTuple):
    """`trials` counts the `diverged` too, and `ranked` has the others, best first."""

    trials: int
    diverged: int
    ranked: "list[EndedTrial]"


def found(study: "Study") -> Found:
    ranked = sorted(study.completed(), key=lambda one: one.score)
    diverged = len(study.diverged())
    return Found(len(ranked) + diverged, diverged, ranked)


def write(
    system: System,
    path: Path,
    kept: dict[str, Any],
    trials: int,
    ranked: "list[EndedTrial]",
    family: str,
    seed: int,
    lean: Lean,
) -> None:
    """`kept` is what the study says it was made on."""
    from xai_epf.files import records

    records.write(
        system,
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
