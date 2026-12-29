"""A pass made, or one begun gone on with."""

from collections.abc import Collection, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from xai_epf import Refusal
from xai_epf.inputs.information_sets import Resolved
from xai_epf.lean import Lean
from xai_epf.models.families import EVERY
from xai_epf.passes import folder
from xai_epf.system import System

if TYPE_CHECKING:
    from xai_epf.protocol.matrices import Matrices
    from xai_epf.protocol.search.study import Making

# The only values a lean variant can change; the rest are imported where they are used.
_READ = ("SEEDS", "TRIALS", "BEST", "EXPLAINED_DAYS")


class Wanted(NamedTuple):
    """`values` are all the declared ones, with those the lean variant changes."""

    information_set: Resolved
    lean: Lean
    values: dict[str, Any]
    families: list[str]


def wanted(set_name: str, lean: Lean, named: list[str] | None) -> Wanted:
    """`named` are families and models, `None` for every family."""
    import xai_epf.lean
    from xai_epf.inputs.information_sets import resolved
    from xai_epf.models import families

    values = xai_epf.lean.chosen(lean, _READ)
    return Wanted(resolved(set_name), lean, values, families.named(named))


def make(
    system: System,
    information_set: Resolved,
    lean: Lean,
    values: dict[str, Any],
    families: list[str],
    answer: str | None,
) -> bool:
    """Return false where the person says no to what is asked.

    A seed that fails stops no other: the pass then ends with the first bug that failed
    one, or with a refusal, and gone on with it does what is missing alone.
    """
    from xai_epf.dataset import stored
    from xai_epf.measures.write import write_main
    from xai_epf.outside import optuna
    from xai_epf.passes import held, matrix_files
    from xai_epf.protocol import matrices
    from xai_epf.protocol.search.trials import Search
    from xai_epf.runner import deleted_days, fingerprints, plans, pool, results
    from xai_epf.runner.continuing import asked, on_disk
    from xai_epf.runner.work import Work
    from xai_epf.terminal import stderr

    set_name = information_set.name
    series, dataset = stored.series(system)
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
    now = fingerprints.fingerprints(system, built.tables(), deleted, dataset)
    makings = _makings(planned.searched, values["SEEDS"], built, now["matrices"])
    passes = on_disk.read(system, lean, set_name)
    found = on_disk.standing(
        system,
        lean,
        set_name,
        passes,
        values["SEEDS"],
        most,
        now,
        makings,
    )
    place = asked.where(
        system, lean, set_name, planned.chosen, passes, found, now, answer
    )
    if place is None:
        return False
    where = place.where
    if set(planned.chosen) <= set(place.holds.complete):
        stderr.tell(
            "Nothing is left to do: every chosen family of the pass "
            f"{where.name} is complete"
        )
        return True
    told = deleted_days.told(deleted) + [
        f"{family}: not fitted, without {', '.join(absent)}"
        for family, absent in lacking.items()
        if family in families
    ]
    if told:
        stderr.tell("\n".join(told) + "\n")
    # Each study created would be a line of Optuna's above the block.
    optuna.quiet()
    # The search refuses before anything of the pass is written.
    search = Search(
        system,
        lean,
        {family: plans.trials(family, values["TRIALS"]) for family in planned.searched},
        makings,
        now,
        set_name,
    )
    matrix_files.write(system, daily, hourly, built.actual, built.reference, where)
    work = Work(
        system,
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
        continued=place.continued,
    )
    bugs = pool.done(
        system,
        work.tasks(),
        folder.workers_log(where),
        work.progress,
        work.returned,
        work.failed,
    )
    holds = held.read(system, where)
    undone = [family for family in planned.chosen if family not in holds.complete]
    if work.progress.failed or undone:
        write_main(system, where, holds)
        raise _unfinished(where, work.progress.failed, bugs, undone)
    results.write(system, where, holds)
    return True


def _makings(
    searched: Collection[str], seeds: Sequence[int], built: "Matrices", matrices: str
) -> dict[tuple[str, int], "Making"]:
    """`matrices` is the fingerprint of those `built`."""
    from xai_epf.models.families import FAMILIES
    from xai_epf.protocol.search.study import making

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
    from xai_epf.files import paths
    from xai_epf.utils import wording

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
