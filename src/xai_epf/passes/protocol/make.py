"""A pass made, or one begun gone on with."""

from collections.abc import Collection, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from xai_epf import Refusal
from xai_epf.door import Door
from xai_epf.information_sets import Resolved
from xai_epf.lean import Lean
from xai_epf.passes import folder
from xai_epf.passes.models.families import EVERY

if TYPE_CHECKING:
    from xai_epf.passes.protocol.matrices import Matrices
    from xai_epf.passes.protocol.search.study import Making

# The values a pass reads from its lean variant, the only ones one can change; the rest
# are imported where they are used.
_READ = ("SEEDS", "TRIALS", "BEST", "EXPLAINED_DAYS")


class Wanted(NamedTuple):
    """What a pass is asked to be: its `values` are its lean variant's among the rest.

    `families` are those it is of, in the order of all of them.
    """

    information_set: Resolved
    lean: Lean
    values: dict[str, Any]
    families: list[str]


def wanted(set_name: str, lean: Lean, named: list[str] | None) -> Wanted:
    """Return what is asked of a pass by its names, one that is none refused.

    `named` are the families and the models it is of, `None` of every one.
    """
    import xai_epf.lean
    from xai_epf.information_sets import resolved
    from xai_epf.passes.models import families

    values = xai_epf.lean.chosen(lean, _READ)
    return Wanted(resolved(set_name), lean, values, families.named(named))


def make(
    door: Door,
    information_set: Resolved,
    lean: Lean,
    values: dict[str, Any],
    families: list[str],
    answer: str | None,
) -> bool:
    """Make a pass, and say whether it was made: not where the person said no.

    It is handed what is `wanted` of it, and the option typed that answers what is asked
    of what stands on disk, `None` where the person is asked.

    What cannot be done is refused before anything of the pass is written. A seed that
    fails stops no other, and the pass then ends with the first bug that failed one, or
    with a refusal: gone on with, it does what is missing alone.
    """
    from xai_epf import terminal
    from xai_epf.dataset import stored
    from xai_epf.passes import held, results
    from xai_epf.passes.measures.write import write_main
    from xai_epf.passes.protocol import (
        asked,
        deleted_days,
        fingerprints,
        matrices,
        matrix_files,
        on_disk,
        plans,
        pool,
    )
    from xai_epf.passes.protocol.search.trials import Search
    from xai_epf.passes.protocol.work import Work

    set_name = information_set.name
    series, dataset = stored.series(door)
    built = matrices.matrices(series, information_set)
    daily, hourly, deleted = built.daily.X, built.hourly.X, built.deleted
    lacking = plans.lacking(EVERY, hourly.columns)
    planned = plans.plans(
        [family for family in families if family not in lacking], values["BEST"]
    )
    if not planned.chosen:
        raise Refusal(f"no chosen family can be fitted with {set_name}")
    most = plans.most(
        [family for family in EVERY if family not in lacking],
        values["BEST"],
        values["TRIALS"],
    )
    now = fingerprints.fingerprints(door, built.tables(), deleted, dataset)
    makings = _makings(planned.searched, values["SEEDS"], built, now["matrices"])
    passes = on_disk.read(door, lean, set_name)
    found = on_disk.standing(
        door,
        lean,
        set_name,
        passes,
        values["SEEDS"],
        most,
        now,
        makings,
    )
    place = asked.where(
        door, lean, set_name, planned.chosen, passes, found, now, answer
    )
    if place is None:
        return False
    where = place.where
    told = deleted_days.told(deleted) + [
        f"{family}: not fitted, without {', '.join(absent)}"
        for family, absent in lacking.items()
        if family in families
    ]
    if told:
        terminal.tell("\n".join(told) + "\n")
    # The search refuses before anything of the pass is written.
    search = Search(
        door,
        lean,
        {family: plans.trials(family, values["TRIALS"]) for family in planned.searched},
        makings,
        now,
        set_name,
    )
    continued = door.exists(where)
    matrix_files.write(door, daily, hourly, built.actual, built.reference, where)
    work = Work(
        door,
        where,
        lean,
        values,
        planned,
        most,
        now,
        deleted,
        information_set,
        search,
        place.holds.records,
        place.holds.files,
        continued=continued,
    )
    bugs = pool.done(
        door,
        work.tasks(),
        folder.workers_log(where),
        work.progress,
        work.returned,
        work.failed,
    )
    holds = held.read(door, where)
    undone = [family for family in planned.chosen if family not in holds.complete]
    if work.progress.failed or undone:
        write_main(door, where, holds)
        raise _unfinished(where, work.progress.failed, bugs, undone)
    results.write(door, where, holds)
    return True


def _makings(
    searched: Collection[str], seeds: Sequence[int], built: "Matrices", matrices: str
) -> dict[tuple[str, int], "Making"]:
    """Return what the study of each family searched is made on at each seed.

    `matrices` is the fingerprint of those `built`.
    """
    from xai_epf.passes.models.families import FAMILIES
    from xai_epf.passes.protocol.search.study import making

    return {
        (family, seed): making(
            family,
            seed,
            built.rows(FAMILIES[family].matrix, in_price=False).X.columns,
            built.deleted,
            built.information,
            matrices,
        )
        for family in searched
        for seed in seeds
    }


def _unfinished(
    where: Path,
    failed: list[tuple[str, int]],
    bugs: list[BaseException],
    undone: list[str],
) -> BaseException:
    """Return what a pass that is not finished ends with.

    `failed` are its seeds that failed, by the `bugs` or by refusals, and `undone` its
    families that are not complete.
    """
    from xai_epf import paths, wording

    if not failed:
        # Only a bug leaves anything to do where no seed failed.
        lacking = wording.with_first(
            len(undone),
            "family is not complete",
            "families are not complete",
            undone[0],
        )
        return RuntimeError(
            f"the pass {where.name} is not finished and no seed failed: {lacking}"
        )
    family, seed = min(failed, key=lambda one: (EVERY.index(one[0]), one[1]))
    seeds = wording.with_first(
        len(failed), "seed failed", "seeds failed", f"{family} seed {seed}"
    )
    log = paths.relative(folder.workers_log(where))
    unfinished = f"the pass {where.name} is not finished: {seeds}; read {log}"
    if not bugs:
        return Refusal(unfinished)
    bugs[0].add_note(unfinished)
    return bugs[0]
