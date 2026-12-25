"""The command `xai-epf run`, the pass of the protocol of Trebbien et al. (2023).

Searches and fits with a single pool: a seed of a family is fitted as soon as its search
has all the trials, while the other seeds are still being searched.
"""

import datetime as dt
from collections.abc import Collection, Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import pandas as pd

from xai_epf import Refusal, parameters
from xai_epf.door import Door
from xai_epf.outside import optuna, sys
from xai_epf.parameters import Lean
from xai_epf.run import block, partition, pass_fingerprints, searches, task_matrices
from xai_epf.run.pool import Task
from xai_epf.run.searcher import Searcher
from xai_epf.run.shared.fitted_model import Fitted
from xai_epf.run.shared.split import Partition
from xai_epf.shared import counted, families, pass_names, paths
from xai_epf.shared.family_folders import completion, pass_files
from xai_epf.shared.information_sets.information import Resolved
from xai_epf.shared.task_label import TaskLabel

# The values a pass reads from `parameters.chosen`, the only ones a lean variant can
# change; the rest are imported where they are used.
_READ = ("SEEDS", "TRIALS", "BEST", "EXPLAINED_DAYS")

# What the pass's tables and figures read of a family, which its record copies from
# `FAMILIES`: whether the Ljung-Box test of its errors is made; whether it is
# interpreted in Part II; whether it is a comparison benchmark; whether it divides the
# rMAE, `"main"`, or a secondary rMAE, `"secondary"`; whether its selection of
# Uniejewski et al. (2016) is counted; and, of the one that has one, the column of the
# day counter.
_COPIED = (
    "ljung_box_tested",
    "interpreted",
    "benchmark",
    "denominator",
    "selection",
    "counter",
)

# The files of a search, per seed: Optuna's study and the record of what it chose.
_STUDY = "seed_{seed}.db"
_RECORD = "seed_{seed}.json"

# The file where each process of a pass writes its output, and where the traces of their
# failures go and what the parent says of them: each trial that diverges, each fit that
# stops and each search finished.
_WORKERS_LOG = "workers.log"


def _plan(family: str) -> dict[str, Any]:
    """Return how a pass plans a family, its entry of its model's `FAMILIES`."""
    if family == "dnn":
        from xai_epf.run.dnn_plan import FAMILIES
    elif family == "elastic_net":
        from xai_epf.run.elastic_net_plan import FAMILIES
    elif family == "lightgbm":
        from xai_epf.run.lightgbm_plan import FAMILIES
    elif family == "date_probe":
        from xai_epf.run.date_probe import FAMILIES
    elif family == "floor":
        from xai_epf.run.floor_train import FAMILIES
    elif family in families.MODELS["naive"]:
        from xai_epf.run.naive_train import FAMILIES
    else:
        raise KeyError(family)
    return FAMILIES[family]


def _benchmark(
    family: str,
    rows: pd.DataFrame,
    actual: pd.DataFrame,
    price: pd.DataFrame,
    training: pd.DatetimeIndex,
    test: pd.DatetimeIndex,
) -> Fitted:
    """Return the fitted model of a comparison benchmark, which explains nothing.

    `rows` are those of the hourly matrix, `actual` the price of its days and `price`
    the whole price series.
    """
    if family == "floor":
        from xai_epf.run import floor_train

        return floor_train.fitted(rows, actual, training, test)
    from xai_epf.run import naive_train

    return naive_train.fitted(family, price, actual, training, test)


def _explained(
    family: str,
    daily: tuple[pd.DataFrame, pd.DataFrame],
    hourly: tuple[pd.DataFrame, pd.Series],
    series: dict[str, list[int]],
    parts: Partition,
    explained: pd.DatetimeIndex,
    seed: int,
    configuration: dict[str, Any],
) -> tuple[Fitted, str]:
    """Return the fitted model of a configuration, with the days `explained` explained.

    It is fitted on one of the two matrices, `daily` or `hourly`, of the information set
    that reads `series`. The interactions are those of the tree's best configuration of
    the seed alone. It also returns how the fit stopped, in a line.
    """
    numbers = configuration["numbers"]
    X, y = hourly
    if family == "dnn":
        from xai_epf.run import dnn_train

        return dnn_train.fitted(*daily, parts, explained, seed, numbers, series)
    if family == "elastic_net":
        from xai_epf.run import elastic_net_train

        return elastic_net_train.fitted(
            X, y, parts.training, parts.test, explained, numbers, series
        )
    from xai_epf.run import attribution
    from xai_epf.shared.groups.column_group import groups

    named = groups(X.columns, series)
    with_interactions = configuration["rank"] == 0
    if family == "date_probe":
        from xai_epf.run.date_probe import with_counter

        X, named = with_counter(X, named)
        with_interactions = False
    return attribution.fitted(
        X,
        y,
        named,
        parts,
        explained,
        seed,
        numbers,
        with_interactions=with_interactions,
    )


def _priced(
    fitted: Fitted,
    reference: pd.Series | None,
    actual: pd.DataFrame,
    days: pd.DatetimeIndex,
) -> Fitted:
    """Return a fitted model predicting in price, if the matrices have a `reference`.

    `days` are the test days, each one with its 24 hours in order in the prediction of
    `fitted`, the distance to the reference of its day. The prediction in price is the
    sum, the actual price that of the matrices, `actual`, and the fitted model saves the
    reference of each row. Without a reference, it returns `fitted` as it is.
    """
    import numpy as np

    from xai_epf.shared.calendar.hours_per_day import HOURS_PER_DAY

    if reference is None:
        return fitted
    of_rows = np.repeat(reference.loc[days].to_numpy(), HOURS_PER_DAY)
    return fitted._replace(
        predicted=of_rows + np.asarray(fitted.predicted, dtype=np.float64),
        actual=actual.loc[days].to_numpy().ravel(),
        arrays={**fitted.arrays, "reference": of_rows},
    )


class _Plans(NamedTuple):
    """How a pass plans its families.

    Of each one, its entry of `FAMILIES`, `plans`, and how many configurations it keeps
    of each seed, `kept`; of each one that keeps any, the family whose search it reads,
    `reads`: the date probe has the tree searched. `searched` are the families searched
    for them, in order.
    """

    plans: dict[str, dict[str, Any]]
    kept: dict[str, int]
    reads: dict[str, str]
    searched: list[str]


def _plans(chosen: Iterable[str], values: dict[str, Any]) -> _Plans:
    """Return how the chosen families are planned, as `_Plans`.

    It is with `values`, the values of `parameters.chosen`.
    """
    plans = {family: _plan(family) for family in chosen}
    kept = {
        family: values["BEST"] if plan["kept"] == "BEST" else plan["kept"]
        for family, plan in plans.items()
    }
    reads = {
        family: plan["searched_as"] for family, plan in plans.items() if kept[family]
    }
    return _Plans(plans, kept, reads, families.in_order(set(reads.values())))


def _otherwise(
    records: dict[str, dict[str, Any]], lean: Lean, fingerprints: dict[str, str]
) -> str | None:
    """Return how a pass that cannot be continued was begun, or `None`.

    It cannot be continued if, by the `records` of its families, other matrices or other
    libraries began it, because its families could not be compared, nor a lean one begun
    with a variant other than the current one, `lean`, which would mix the values of two
    in it. Different code does not prevent it: if the change is one of method, and not a
    comment, a figure or a flow already made, whoever continues it must know it.
    """
    then = [
        other
        for name, other in pass_fingerprints.DIFFERENT.items()
        if name != "code"
        and any(made.get(name) != fingerprints[name] for made in records.values())
    ]
    if then:
        return f"was begun with {' and '.join(then)}"
    begun = {made.get("lean") for made in records.values()}
    variants = sorted(map(str, begun - {lean}))
    if variants:
        return f'was begun with "{parameters.flag(variants[0])}"'
    return None


def _other_code(
    records: dict[str, dict[str, Any]], fingerprints: dict[str, str]
) -> bool:
    """Say whether some family of a pass was begun with different code, by `records`."""
    return any(made.get("code") != fingerprints["code"] for made in records.values())


def _progress(
    records: dict[str, dict[str, Any]],
    files: dict[str, dict[tuple[int, int], Path]],
    values: dict[str, Any],
    readable: list[str],
) -> list[str]:
    """Return how far each family of a pass has got, as the pass's block does.

    Of each family of `readable`, those the pass's matrices let be fitted, the finished
    seeds and the fits it has of all those of its plan, by its `records` and the `files`
    of its fitted models, with `values`, the values of `parameters.chosen` it was begun
    with: a seed without a plan has as many as it will keep, and a family that has no
    record yet, all to do.
    """
    planned = _plans(families.EVERY, values)
    # A family that is not searched fits a single one, without numbers.
    most = dict.fromkeys(readable, 1) | {
        family: min(
            planned.kept[family],
            _trials(_searcher_of(searched).trials, values["TRIALS"]),
        )
        for family, searched in planned.reads.items()
    }
    columns = {
        family: _advanced(
            records.get(family), files.get(family, {}), most[family], values["SEEDS"]
        )
        for family in readable
    }
    return list(block.aligned(columns).values())


def _advanced(
    record: dict[str, Any] | None,
    files: dict[tuple[int, int], Path],
    most: int,
    seeds: Sequence[int],
) -> list[tuple[int, int, str] | None]:
    """Return the counts of a family of a pass, as `block.aligned` takes them.

    By its `record` and the `files` of its fitted models. A seed without a plan has
    `most` fits to do.
    """
    recorded = {} if record is None else completion.recorded(record)
    absent = completion.missing(record, files) if record and recorded else {}
    planned = [len(recorded[seed]) if seed in recorded else most for seed in seeds]
    lacking = [
        len(absent.get(seed, [])) if seed in recorded else most for seed in seeds
    ]
    finished = sum(seed in recorded and seed not in absent for seed in seeds)
    return [
        (finished, len(seeds), "seed"),
        None,
        (sum(planned) - sum(lacking), sum(planned), "fit"),
    ]


def _on_disk(
    door: Door,
    lean: Lean,
    values: dict[str, Any],
    searched: list[str],
    columns: dict[str, pd.Index],
    deleted: Collection[dt.date],
    information_set: Resolved,
    fingerprints: dict[str, str],
) -> list[tuple[list[Path], str]]:
    """Return what a new pass would replace: of each thing, the paths and a line.

    It is everything in the folder of the passes of the kind, and each study the pass
    would open, of the families of `searched` at the seeds of `values`, the values of
    `parameters.chosen`, that was made otherwise, with its record. `columns`, those of
    each matrix, by its name, `deleted`, the days the matrices lack, and `fingerprints`
    are the pass's, and the passes and the studies, those of `information_set`.
    """
    set_name = information_set.name
    readable, _ = _readable(families.EVERY, columns["hourly"])
    named = pass_names.names(door, lean, set_name)
    runs = paths.runs(lean, set_name)
    passes = [
        (
            [path],
            _told_pass(door, path, lean, values, readable, fingerprints)
            if path.name in named
            else _told_other(door, path),
        )
        for path in (door.iterdir(runs) if door.exists(runs) else ())
    ]
    studies = [
        _outdated(
            door,
            lean,
            family,
            seed,
            columns,
            deleted,
            information_set,
            fingerprints["matrices"],
        )
        for family in searched
        for seed in values["SEEDS"]
    ]
    return passes + [study for study in studies if study is not None]


def _told_other(door: Door, path: Path) -> str:
    """Return the line of what stands among the passes and is none of them."""
    if not door.is_dir(path):
        return f"{paths.relative(path)}: is not a pass"
    files = sum(door.is_file(one) for one in door.glob(path, "**/*"))
    count = counted.counted(files, "file", "files")
    return f"{paths.relative(path)}/: {count}, is not a pass"


def _told_pass(
    door: Door,
    path: Path,
    lean: Lean,
    values: dict[str, Any],
    readable: list[str],
    fingerprints: dict[str, str],
) -> str:
    """Return the lines of a pass, and why it cannot be continued where it cannot.

    One that could be says how far each family has got, and whether it was begun with
    different code.
    """
    records, files, _ = pass_files.read(door, path)
    otherwise = _otherwise(records, lean, fingerprints)
    if otherwise is not None:
        return f"The pass {path.name} {otherwise}"
    code = ", begun with different code" if _other_code(records, fingerprints) else ""
    progress = _progress(records, files, values, readable)
    return "\n".join([f"{paths.relative(path)}/{code}", *progress])


def _outdated(
    door: Door,
    lean: Lean,
    family: str,
    seed: int,
    columns: dict[str, pd.Index],
    deleted: Collection[dt.date],
    information_set: Resolved,
    fingerprint: str,
) -> tuple[list[Path], str] | None:
    """Return the paths and the line of a study made otherwise, or `None`.

    It is the study of a family in a seed, which it does not create if it is not there,
    against the matrices whose `columns`, `deleted` days, `information_set` and
    `fingerprint` it takes; its record goes with it.
    """
    searcher = _searcher_of(family)
    folder = _folder(lean, information_set.name, family)
    store, kept = _study(folder, seed), _record(folder, seed)
    if not door.exists(store):
        return None
    study = optuna.loaded(store, family, seed)
    why = searches.made_otherwise(
        study,
        columns[searcher.matrix],
        deleted,
        information_set,
        seed,
        searcher.space,
        searcher.fixed,
        fingerprint,
    )
    if why is None:
        return None
    trials = counted.counted(study.count(), "trial", "trials")
    return (
        [store, *([kept] if door.exists(kept) else [])],
        f"{paths.relative(store)}: {trials}, made {why}",
    )


def _replaced(
    door: Door, found: list[tuple[list[Path], str]], lean: Lean, set_name: str
) -> None:
    """Delete each path of `found`, once seen to be all of the kind and of the set.

    The kind is `lean`, and the set, the information set `set_name`. Before deleting
    any, it fails if one is not there or is not in the folder of the passes or of the
    searches of the kind and of the set: it never deletes anything from outside.
    """
    roots = (paths.runs(lean, set_name), paths.searches(lean, set_name))
    every = [path for held, _ in found for path in held]
    strays = [
        path
        for path in every
        if not door.exists(path) or not any(map(path.is_relative_to, roots))
    ]
    if strays:
        raise ValueError(
            f"{paths.relative(strays[0])} is no longer there, or is not in the folder "
            "of the passes or of the searches of the kind"
        )
    for path in every:
        if door.is_dir(path):
            door.rmtree(path)
        else:
            door.unlink(path)


def _where(
    door: Door,
    lean: Lean,
    values: dict[str, Any],
    chosen: list[str],
    searched: list[str],
    columns: dict[str, pd.Index],
    deleted: Collection[dt.date],
    information_set: Resolved,
    fingerprints: dict[str, str],
    answer: str | None,
) -> Path:
    """Return where the pass is made: a new one of today, or the kind's one continued.

    The passes and the studies are those of `information_set`, and `columns` and
    `deleted` are of its matrices, as `_on_disk` takes them. With
    nothing in the folder of the passes of the kind and no study made otherwise, it is a
    new one. If not, it shows each thing of it and asks whether it is replaced: with
    `y`, it deletes it and makes a new one; with `n`, if the newest pass of the form of
    the kind can be continued and some family of `chosen`, the chosen ones, is not
    complete in it, it asks whether it is continued, saying its different code if it was
    begun with one. Any other `n` stops the command. `answer`, `replace` or `continue`,
    answers the questions without a terminal as the options of its name do, and `None`
    asks them. It refuses without a terminal or without an answer, and then deletes
    nothing.
    """
    from xai_epf import Declined

    set_name = information_set.name
    found = _on_disk(
        door, lean, values, searched, columns, deleted, information_set, fingerprints
    )
    if not found:
        return _new(lean, set_name)
    sys.tell("\n\n".join(line for _, line in found) + "\n")
    flag = f"--{answer}" if answer else None
    if flag is None and not sys.interactive():
        raise Refusal(
            "without a terminal, whether what is on disk is replaced cannot be asked"
        )
    question = "Replace what is on disk? [y/n] "
    if _answered(door, question, flag, given=answer == "replace"):
        _replaced(door, found, lean, set_name)
        return _new(lean, set_name)
    latest, other = _continuable(door, lean, set_name, chosen, fingerprints)
    if latest is None:
        raise Declined
    code = " with different code" if other else ""
    question = f"Continue the pass {latest.name}{code}? [y/n] "
    if not _answered(door, question, flag, given=answer == "continue"):
        raise Declined
    return latest


def _new(lean: Lean, set_name: str) -> Path:
    """Return the folder of a new pass, which begins now."""
    name = pass_names.new_name(lean, set_name, dt.datetime.now().astimezone())
    return paths.runs(lean, set_name) / name


def _answered(door: Door, question: str, flag: str | None, *, given: bool) -> bool:
    """Return the answer to a yes-or-no question, and leave a blank line.

    With the option `flag`, the answer is `given`, which is written after the question
    instead of asking it; without it, `None`, it is asked, and what is on disk may have
    changed meanwhile. It refuses the input ending without any answer.
    """
    if flag is not None:
        sys.tell(f"{question}{'y' if given else 'n'} ({flag})")
        answer = given
    else:
        answer = _yes_or_no(question)
        door.end_moment()
        if answer is None:
            raise Refusal("no answer, what is on disk is kept")
    sys.tell("")
    return answer


def _continuable(
    door: Door,
    lean: Lean,
    set_name: str,
    chosen: list[str],
    fingerprints: dict[str, str],
) -> tuple[Path | None, bool]:
    """Return the kind's and the information set's last pass if it can be continued.

    It also returns whether it was begun with different code. If it cannot, `None` and
    false: if there is none, if all the families of `chosen`, the chosen ones, are
    complete in it, or if it was begun otherwise, as `_otherwise` says.
    """
    named = pass_names.names(door, lean, set_name)
    if not named:
        return None, False
    latest = paths.runs(lean, set_name) / named[-1]
    records, _, complete = pass_files.read(door, latest)
    if set(chosen) <= set(complete) or _otherwise(records, lean, fingerprints):
        return None, False
    return latest, _other_code(records, fingerprints)


def _readable(
    chosen: Sequence[str], columns: Iterable[str]
) -> tuple[list[str], list[str]]:
    """Return the families of `chosen` that can be fitted with some matrices.

    A family that declares the columns it reads, `reads`, is not fitted if those of the
    hourly matrix, `columns`, lack any of them. It also returns a line for each one that
    cannot, which says so.
    """
    columns = set(columns)
    missing = {
        family: [one for one in _plan(family).get("reads", ()) if one not in columns]
        for family in chosen
    }
    said = [
        f"{family}: not fitted, without {', '.join(lacking)}"
        for family, lacking in missing.items()
        if lacking
    ]
    return [family for family in chosen if not missing[family]], said


def _said(deleted: dict[dt.date, str | list[str]]) -> list[str]:
    """Return the lines that say the deleted days of the period, `deleted`.

    First how many they are, and how many weeks of how many; then, a line per stretch of
    consecutive days with the same reason.
    """
    from xai_epf.parameters import DEVELOPMENT
    from xai_epf.run.deletion_reasons import NO_WHOLE_WEEK, WEEK
    from xai_epf.shared.calendar.days_per_week import DAYS_PER_WEEK

    days = (DEVELOPMENT[1] - DEVELOPMENT[0]).days + 1
    weeks = sum(why != NO_WHOLE_WEEK for why in deleted.values()) // DAYS_PER_WEEK
    gone = counted.counted(len(deleted), "deleted day", "deleted days")
    of_them = counted.counted(weeks, "week", "weeks")
    lines = [f"{gone} of the period, {of_them} of {days // DAYS_PER_WEEK}"]
    stretches: list[tuple[dt.date, dt.date, str | list[str]]] = []
    for day, why in deleted.items():
        first, last, before = stretches[-1] if stretches else (day, day, None)
        if before == why and (day - last).days == 1:
            stretches[-1] = (first, day, why)
        else:
            stretches.append((day, day, why))
    for first, last, why in stretches:
        shown = f"{first}" if first == last else f"from {first} to {last}"
        if why == WEEK:
            said = "its week"
        elif why == NO_WHOLE_WEEK:
            said = "no whole week"
        else:
            said = f"without {', '.join(why)}"
        lines.append(f"{shown}: {said}")
    return lines


class _FitResult(NamedTuple):
    """What the task of a fit returns.

    How many seconds it took, how the fit stopped, `said`, `None` of one that does not
    stop, and when it began, in local time with its difference from UTC.
    """

    seconds: float
    said: str | None
    started: str


def _fit(
    family: str,
    folder: Path,
    seed: int,
    configuration: dict[str, Any],
    explained_days: int | None,
    fingerprints: dict[str, str],
    set_name: str,
) -> _FitResult:
    """Fit, score and save a configuration of a family in a seed, a task of `pool`.

    It fits it with the matrices of the information set `set_name`, and explains the
    first `explained_days` test days, all with `None`, of a family that is no
    benchmark. It refuses code, matrices or libraries that are not those of
    `fingerprints`, the fingerprints the pass was begun or continued with.
    """
    import time

    from xai_epf.run.record import save_model
    from xai_epf.shared.family_folders.fitted_files import fitted_file

    # The process of the task has a door of its own: the pass's is in the parent.
    door = Door()
    built = task_matrices.built_for(door, set_name, fingerprints)
    # With the difference from UTC, because local time alone repeats when the clock goes
    # back in October.
    started = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    clock = time.time()
    parts = partition.partition(seed, built.deleted, built.information.gap)
    explained = said = None
    if _plan(family)["benchmark"]:
        rows, _ = built.hourly
        fitted = _benchmark(
            family, rows, built.actual, built.price, parts.training, parts.test
        )
    else:
        explained = parts.test[:explained_days]
        found, said = _explained(
            family,
            built.daily,
            built.hourly,
            built.information.series,
            parts,
            explained,
            seed,
            configuration,
        )
        fitted = _priced(found, built.reference, built.actual, parts.test)
    rank = configuration["rank"]
    save_model(door, fitted_file(folder, seed, rank), parts, explained, fitted, rank)
    return _FitResult(time.time() - clock, said, started)


def _ordered[Held](by_seed: dict[str, Held]) -> dict[str, Held]:
    """Return a dictionary of seeds, written as text, in seed order."""
    return dict(sorted(by_seed.items(), key=lambda item: int(item[0])))


def _planned(
    record: dict[str, Any], seed: int, configurations: list[dict[str, Any]]
) -> None:
    """Put in a family's `record` the plan of a seed, which no longer changes."""
    planned = record["configurations"] | {str(seed): configurations}
    record["configurations"] = _ordered(planned)


def _timed(
    record: dict[str, Any],
    seed: int,
    rank: int,
    seconds: float,
    code: str,
    started: str,
    load: tuple[float, float, float] | None,
) -> None:
    """Put in a family's `record` the time, the code and the load of a fit.

    The seconds, the code, `code`, when it began, `started`, and the machine's load when
    it returned, `load`, each beside those of the other fits, by seed and rank.
    """
    for field, value in (
        ("seconds", round(seconds, 1)),
        ("codes", code),
        ("started", started),
        ("load", load),
    ):
        # The record of a pass begun before all but the seconds were saved lacks them.
        seeds = record.get(field, {})
        ranks = _ordered(seeds.get(str(seed), {}) | {str(rank): value})
        record[field] = _ordered(seeds | {str(seed): ranks})


class _Run:
    """A pass: the plans of the chosen families, their search and the queue of fits.

    It gives the pool the tasks family by family, and the plan of a seed of a searched
    family when its search has all the trials.
    """

    def __init__(
        self,
        door: Door,
        where: Path,
        lean: Lean,
        values: dict[str, Any],
        planned: _Plans,
        fingerprints: dict[str, str],
        deleted: dict[dt.date, str | list[str]],
        information_set: Resolved,
        searching: "_Search",
        *,
        continued: bool,
    ) -> None:
        """Begin the pass at `where`, or go on with it, and make each plan it can.

        `lean` is the lean variant, `values` the values of `parameters.chosen`,
        `planned` how the chosen families are planned, and `fingerprints`, `deleted` and
        `information_set`, the pass's, the last two of its matrices. `searching` is the
        search of the families `planned` says, and `continued` whether the pass had
        begun. It writes the record of each family that has none yet, and the block is
        shown from here.
        """
        self.door, self.where, self.values = door, where, values
        self.fingerprints = fingerprints
        self.set_name = information_set.name
        self.searching = searching
        # The record of each family, which only this process writes, and the files of
        # its fitted models as the pass begins or goes on.
        self.records, files, _ = pass_files.read(door, where)
        self.plans, self.kept, self.reads, self.searched = planned
        self.chosen = families.in_order(self.plans)
        # The families the pass does something of.
        self.busy = families.in_order({*self.chosen, *self.searched})
        for family in self.chosen:
            if family not in self.records:
                self._begun(family, lean, deleted, information_set)
        for family, seed in self._seeds_of(self.chosen):
            if seed not in completion.recorded(self.records[family]):
                self.planned(family, seed)
        recorded = {
            family: completion.recorded(self.records[family]) for family in self.chosen
        }
        missing = {
            family: completion.missing(self.records[family], files.get(family, {}))
            for family in self.chosen
        }
        self.block = block.make_block(
            f"{'Continuing pass' if continued else 'Pass'} {where.name}",
            {
                family: {
                    seed: self._units(family, seed, recorded, missing)
                    for seed in values["SEEDS"]
                }
                for family in self.busy
            },
        )
        for family, seed in self._seeds_of(self.searched):
            why = self.searching.unscored(family, seed)
            if why is not None:
                self.block.stop(family, seed, why)
        # The configurations of each family and seed planned and not fitted yet, in the
        # order of their ranks.
        self.queue = {
            (family, seed): absent
            for family, seeds in missing.items()
            for seed, absent in seeds.items()
        }

    def _seeds_of(self, named: Iterable[str]) -> Iterator[tuple[str, int]]:
        """Return each family of `named` with each of its seeds, in order."""
        import itertools

        return itertools.product(named, self.values["SEEDS"])

    def _begun(
        self,
        family: str,
        lean: Lean,
        deleted: dict[dt.date, str | list[str]],
        information_set: Resolved,
    ) -> None:
        """Write the record of a family of the pass, without any plan or fit yet."""
        from xai_epf.shared.information_sets import information

        plan = self.plans[family]
        self.records[family] = {
            "family": family,
            "lean": lean,
            **self.fingerprints,
            "fixed": plan["fixed"],
            **{name: plan[name] for name in _COPIED if name in plan},
            "configurations": {},
            "seconds": {},
            "codes": {},
            "started": {},
            "load": {},
            "information": information.recorded(
                information_set.name, information_set.series, information_set.reference
            ),
            "gap": information_set.gap,
            "deleted": deleted,
            # The trials are those of the search, which carries each configuration.
            "settings": {
                name: value for name, value in self.values.items() if name != "TRIALS"
            },
        }
        self._save(family)

    def _save(self, family: str) -> None:
        """Write the record of a family of the pass as it stands."""
        from xai_epf.shared.family_folders import family_record

        family_record.write(self.door, self.where / family, self.records[family])

    def planned(self, family: str, seed: int) -> list[dict[str, Any]] | None:
        """Make, save and return the plan of a seed of a family, or `None` if it cannot.

        It cannot while the search of the seed the family reads is not finished, nor if,
        once finished, it has no trial that scores. Of a searched family, it first
        copies the seed's study to the pass, into the folder of the family that made it,
        if it is not there yet.
        """
        made = None
        if self.kept[family]:
            reads = self.reads[family]
            made = self.searching.found(reads, seed)
            if made is None or not made["ranked"]:
                return None
            # Before the plan: a continued pass does not make a seed's again, and a stop
            # between the two would leave it without a copy.
            copy = _study(self.where / reads, seed)
            if not self.door.exists(copy):
                self.door.copy_database(self.searching.store(reads, seed), copy)
        configured = _configurations(made, self.kept[family])
        _planned(self.records[family], seed, configured)
        self._save(family)
        return configured

    def _units(
        self,
        family: str,
        seed: int,
        recorded: dict[str, dict[int, list[dict[str, Any]]]],
        missing: dict[str, dict[int, list[dict[str, Any]]]],
    ) -> dict[str, tuple[int, int]]:
        """Return the units of each kind of a family's seed, and those it already has.

        `recorded` and `missing` are the plan of each family and its missing fits, as
        `completion.missing` says.
        """
        found = {}
        if family in self.searched:
            found["trial"] = self.searching.counts(family, seed)
        if family in self.chosen:
            configured = recorded[family].get(seed)
            if configured is None:
                # Before the plan, those it will keep at most; a family that reads a
                # search that is not made does not know its trials.
                kept = self.kept[family]
                trials = self.searching.trials.get(self.reads[family], kept)
                found["fit"] = (min(kept, trials), 0)
            else:
                absent = missing[family].get(seed, [])
                found["fit"] = (len(configured), len(configured) - len(absent))
        return found

    def tasks(self) -> "Iterator[Task[_FitResult | _TrialResult] | None]":
        """Yield the pass's tasks, a generator the pool reads.

        Each one is the first ready one of the first family, in the order of the
        families, that has any: of its seeds in order, the trials of a seed and then its
        fits. A family that only has pending ones is skipped, and `None` means that none
        has any ready while the missing trials wait for those that have not returned
        yet.
        """
        while True:
            task = self._next()
            if task is None and not self.searching.in_flight():
                return
            yield task

    def _next(self) -> "Task[_FitResult | _TrialResult] | None":
        """Return the next task of `tasks`, or `None` if none is ready."""
        for family, seed in self._seeds_of(self.busy):
            task = self._ready(family, seed)
            if task is not None:
                return task
        return None

    def _ready(
        self, family: str, seed: int
    ) -> "Task[_FitResult | _TrialResult] | None":
        """Return the next task of a family's seed, or `None` if it has none ready."""
        if self.block.stopped(family, seed):
            return None
        if family in self.searched:
            task = self.searching.ask(family, seed)
            if task is not None:
                return task
        queued = self.queue.get((family, seed))
        if not queued:
            return None
        configuration = queued.pop(0)
        return (
            (family, seed, "fit", configuration["rank"]),
            _fit,
            (
                family,
                self.where / family,
                seed,
                configuration,
                self.values["EXPLAINED_DAYS"],
                self.fingerprints,
                self.set_name,
            ),
        )

    def returned(self, label: TaskLabel, result: "_FitResult | _TrialResult") -> None:
        """Save what a task returns, a fit or a trial.

        Of a fit, the seconds, the code that made it, when it began and the machine's
        load when it returns, and how it stopped, to the file of the processes. When
        with the trial the seed's search is finished, it plans each chosen family that
        reads it, and puts its fits in the queue.
        """
        from xai_epf.outside import os

        family, seed, _, rank = label
        if isinstance(result, _FitResult):
            seconds, said, started = result
            _timed(
                self.records[family],
                seed,
                rank,
                seconds,
                self.fingerprints["code"],
                started,
                os.machine_load(),
            )
            self._save(family)
            if said is not None:
                self.door.append(
                    self.where / _WORKERS_LOG,
                    [f"{family} seed {seed} fit {rank}: {said}"],
                )
            return
        if self.searching.returned(label, result) is None:
            return
        why = self.searching.unscored(family, seed)
        if why is not None:
            self.block.stop(family, seed, why)
            return
        for other in self.chosen:
            if self.reads.get(other) != family or seed in completion.recorded(
                self.records[other]
            ):
                continue
            configured = self.planned(other, seed)
            if configured is not None:
                self.block.plan(other, seed, len(configured))
                # A list of its own, as the queue empties it and the record keeps its.
                self.queue[other, seed] = list(configured)

    def failed(self, label: TaskLabel) -> None:
        """Mark a trial that returned no result as failed in the search."""
        if label[2] == "trial":
            self.searching.failed(label)


def main(
    door: Door, set_name: str, lean: Lean, named: list[str] | None, answer: str | None
) -> None:
    """Make a pass, the command `xai-epf run`.

    It is of the information set `set_name` and of the families `named` says. Before
    writing anything, it asks whether what is on disk is replaced or continued, as
    `_where` says, a pass begun with different code too, and says the deleted days of
    the period and the chosen families the information set's matrices do not let be
    fitted, which leave it. It searches what is missing and, with the same processes,
    fits each planned configuration missing, as `completion.missing` says, and saves in
    the family's record the code that made it. A seed of a family that is not searched
    gets the plan at once, and one of a searched one, the best configurations of its
    search once it has it finished; the plan stays in the family's record and no longer
    changes. It draws the figures if no seed failed, and if not, writes its main metrics
    of Part I. It refuses before writing the pass what it cannot do; a refused study
    leaves in the folder of the searches those opened before, new and without any trial,
    which the next pass restarts on opening them. If some seed failed, it ends once the
    others are finished: with the first bug that failed one, as a continued pass fits
    what is missing once it is fixed, or, without any bug, with a refusal. It ends with
    a `RuntimeError` if, without any failure, some family lacks the plan of a seed or a
    fit.
    """
    from xai_epf.parameters import THREADS, WORKERS
    from xai_epf.run import day_files, matrix, pool
    from xai_epf.shared import figures, tables
    from xai_epf.shared.information_sets import resolved_set

    values = parameters.chosen(lean, _READ)
    information_set = resolved_set.resolved(set_name)
    series, dataset = day_files.series(door)
    matrices = matrix.matrices(series, information_set)
    (X, _), (rows, _) = matrices.daily, matrices.hourly
    columns, deleted = {"daily": X.columns, "hourly": rows.columns}, matrices.deleted
    chosen, skipped = _readable(_named(named), rows.columns)
    if not chosen:
        raise Refusal(f"no chosen family can be fitted with {information_set.name}")
    fingerprints = pass_fingerprints.fingerprints(
        door, matrices.tables(), deleted, dataset
    )
    planned = _plans(chosen, values)
    where = _where(
        door,
        lean,
        values,
        chosen,
        planned.searched,
        columns,
        deleted,
        information_set,
        fingerprints,
        answer,
    )
    said = (_said(deleted) if deleted else []) + skipped
    if said:
        sys.tell("\n".join(said) + "\n")
    # The search refuses before anything of the pass is written.
    searching = _Search(
        door,
        lean,
        planned.searched,
        values["SEEDS"],
        values["TRIALS"],
        columns,
        deleted,
        information_set,
        fingerprints,
        where / _WORKERS_LOG,
    )
    continued = door.exists(where)
    day_files.write(door, X, rows, matrices.actual, matrices.reference, where)
    run = _Run(
        door,
        where,
        lean,
        values,
        planned,
        fingerprints,
        deleted,
        information_set,
        searching,
        continued=continued,
    )
    bugs: list[BaseException] = []
    pool.done(
        door,
        run.tasks(),
        WORKERS,
        THREADS,
        where / _WORKERS_LOG,
        run.block,
        run.returned,
        run.failed,
        bugs.append,
    )
    records, files, complete = pass_files.read(door, where)
    if run.block.failed:
        tables.write_main(door, where, records, files, complete)
        seeds = _counted_failed(run.block.failed, families.EVERY)
        log = paths.relative(where / _WORKERS_LOG)
        unfinished = f"the pass {where.name} is not finished: {seeds}; read {log}"
        if bugs:
            bugs[0].add_note(unfinished)
            raise bugs[0]
        raise Refusal(unfinished)
    undone = [family for family in chosen if family not in complete]
    if undone:
        tables.write_main(door, where, records, files, complete)
        # With no failed seed, only an error of the code leaves anything to do there,
        # and it shows its traceback.
        lacking = counted.with_first(
            len(undone),
            "family is not complete",
            "families are not complete",
            undone[0],
        )
        raise RuntimeError(
            f"the pass {where.name} is not finished and no seed failed: {lacking}"
        )
    figures.draw(door, where, records, files, complete)


def _named(names: list[str] | None) -> list[str]:
    """Return the families `names` says, in order.

    All if `names` is `None`, and none if none is there. A model says all its families,
    and where a model and a family are named the same, the name is the model's:
    `lightgbm` means the tree and its date probe. It refuses a name that is no family
    and no model.
    """
    from xai_epf.shared.families import EVERY, MODELS, in_order

    if names is None:
        return list(EVERY)
    unknown = [name for name in names if name not in MODELS and name not in EVERY]
    if unknown:
        quoted = ", ".join(f'"{name}"' for name in unknown)
        verb = "is" if len(unknown) == 1 else "are"
        raise Refusal(
            f"{quoted} {verb} no family or model; the families: "
            f"{', '.join(EVERY)}; the models: {', '.join(MODELS)}"
        )
    return in_order({family for name in names for family in MODELS.get(name, (name,))})


def _counted_failed(failed: list[tuple[str, int]], order: Sequence[str]) -> str:
    """Return `2 seeds failed, the first lightgbm seed 3`.

    `failed` are the failed seeds, `(family, seed)`, and the first is in the order of
    the families, `order`.
    """
    family, seed = min(failed, key=lambda one: (order.index(one[0]), one[1]))
    return counted.with_first(
        len(failed), "seed failed", "seeds failed", f"{family} seed {seed}"
    )


def _searcher_of(family: str) -> Searcher:
    """Return the `SEARCH` of the model of a searched family."""
    if family == "dnn":
        from xai_epf.run.dnn_search import SEARCH
    elif family == "elastic_net":
        from xai_epf.run.elastic_net_search import SEARCH
    elif family == "lightgbm":
        from xai_epf.run.lightgbm_search import SEARCH
    else:
        raise KeyError(family)
    return SEARCH


class _TrialResult(NamedTuple):
    """What the task of a trial returns.

    The numbers, the values it drew in the form in which the fit takes them, the score
    and where the fit stopped, `stop`, what the study saves of it.
    """

    numbers: dict[str, Any]
    score: float
    stop: dict[str, Any]


def _trial(
    family: str,
    seed: int,
    drawn: dict[str, Any],
    fingerprints: dict[str, str],
    set_name: str,
) -> _TrialResult:
    """Fit the values of a trial, `drawn`, of a family in a seed, a task of `pool`.

    It is fitted with the training rows and scored on the validation ones, and the
    matrix gives it no other. It refuses code, matrices or libraries that are not those
    of `fingerprints`, the fingerprints the pass was begun or continued with, the
    matrices those of the information set `set_name`.
    """
    built = task_matrices.built_for(Door(), set_name, fingerprints)
    X, y = getattr(built, _searcher_of(family).matrix)
    parts = partition.partition(seed, built.deleted, built.information.gap)
    training, validating = X.index.isin(parts.training), X.index.isin(parts.validation)
    train, validate = (X[training], y[training]), (X[validating], y[validating])
    if family == "dnn":
        from xai_epf.run import dnn_search

        return _TrialResult(*dnn_search.tried(drawn, train, validate, seed))
    if family == "elastic_net":
        from xai_epf.run import elastic_net_search

        return _TrialResult(*elastic_net_search.tried(drawn, train, validate))
    if family == "lightgbm":
        from xai_epf.run import lightgbm_search

        return _TrialResult(*lightgbm_search.tried(drawn, train, validate, seed))
    raise KeyError(family)


class _Search:
    """The search of a pass: the study of each family that is searched, at each seed.

    It carries the requested trials that have not returned yet and the record of each
    seed that already has all its trials.
    """

    def __init__(
        self,
        door: Door,
        lean: Lean,
        searched: list[str],
        seeds: Sequence[int],
        trials: int | None,
        columns: dict[str, pd.Index],
        deleted: Collection[dt.date],
        information_set: Resolved,
        fingerprints: dict[str, str],
        log: Path,
    ) -> None:
        """Open the study of each family of `searched` at each seed of `seeds`.

        The trials of each seed are the family's, and at most `trials`, if it is not
        `None`. `columns`, those of each matrix, by its name, `deleted`, the days the
        matrices lack, and `fingerprints` are the pass's, and `log`, the file of its
        processes, where each trial that diverges and each search finished go. The
        studies are those of `information_set`. It refuses a study made otherwise before
        saving any record, and saves that of each seed that already has all its trials.
        """
        # In the parent, each study it creates would be a line of Optuna's above the
        # block.
        optuna.quiet()
        self.door = door
        self.lean, self.fingerprints = lean, fingerprints
        self.set_name = information_set.name
        self.log = log
        self.trials = {
            family: _trials(_searcher_of(family).trials, trials) for family in searched
        }
        self.studies = {
            (family, seed): self._opened(
                family, seed, columns, deleted, information_set
            )
            for family in searched
            for seed in seeds
        }
        # The trials each seed has, and the trial requested by each task that has not
        # returned yet. A trial that diverges counts there, as in the search of Marcjasz
        # et al. (2023), where Optuna's `optimize` counts it among its own, and no other
        # is requested in its place.
        self.done = {
            key: len(study.completed()) + len(study.diverged())
            for key, study in self.studies.items()
        }
        self.pending: dict[TaskLabel, optuna.Trial] = {}
        # The trials of a wave requested from Optuna that have not been given yet. They
        # do not count as pending: those of a failed seed are never given, and the pass
        # would not end.
        self.queued: dict[
            tuple[str, int], list[tuple[optuna.Trial, dict[str, Any]]]
        ] = {key: [] for key in self.studies}
        self.records: dict[tuple[str, int], dict[str, Any]] = {}
        for family, seed in self.studies:
            if self.done[family, seed] >= self.trials[family]:
                self._saved(family, seed)

    def _opened(
        self,
        family: str,
        seed: int,
        columns: dict[str, pd.Index],
        deleted: Collection[dt.date],
        information_set: Resolved,
    ) -> optuna.Study:
        """Return the study of a family in a seed, opened with the pass's matrices."""
        searcher = _searcher_of(family)
        return searches.opened(
            self.door,
            self.store(family, seed),
            family,
            seed,
            searcher.grid,
            searcher.space,
            searcher.fixed,
            columns[searcher.matrix],
            deleted,
            information_set,
            self.fingerprints["matrices"],
        )

    def ask(self, family: str, seed: int) -> Task[_TrialResult] | None:
        """Return the task of the next trial of a family in a seed, or `None`.

        A family that is searched in waves, with `TRIALS_PER_WAVE`, requests each one
        whole when the previous one has returned whole, and gives its trials one by one.
        `None` if the seed has already requested all its trials, or if its wave still
        has pending ones.
        """
        searcher, queued = _searcher_of(family), self.queued[family, seed]
        if not queued:
            out = sum(label[:2] == (family, seed) for label in self.pending)
            left = self.trials[family] - self.done[family, seed] - out
            wave = searcher.per_wave
            if left <= 0 or (out and wave > 1):
                return None
            study = self.studies[family, seed]
            for _ in range(min(wave, left)):
                trial = study.ask()
                queued.append((trial, searcher.drawn(trial)))
        trial, drawn = queued.pop(0)
        label = (family, seed, "trial", trial.number)
        self.pending[label] = trial
        return label, _trial, (family, seed, drawn, self.fingerprints, self.set_name)

    def store(self, family: str, seed: int) -> Path:
        """Return the file of a family's study in a seed."""
        return _study(_folder(self.lean, self.set_name, family), seed)

    def in_flight(self) -> bool:
        """Say whether some requested trial has not returned yet."""
        return bool(self.pending)

    def returned(self, label: TaskLabel, result: _TrialResult) -> dict[str, Any] | None:
        """Save in its study what a trial returns.

        It returns the seed's record if with this trial it has them all, and says so in
        the file of the processes, and if not, `None`.
        """
        family, seed, _, number = label
        numbers, score, stop = result
        if searches.told(
            self.pending.pop(label),
            numbers,
            score,
            stop,
            self.fingerprints,
        ):
            self.door.append(
                self.log, [f"{family} seed {seed} trial {number} diverged: {score}"]
            )
        self.done[family, seed] += 1
        trials = self.trials[family]
        if self.done[family, seed] < trials:
            return None
        whole = "its trial" if trials == 1 else f"its {trials} trials"
        self.door.append(
            self.log, [f"{family} seed {seed}: search finished with {whole}"]
        )
        return self._saved(family, seed)

    def failed(self, label: TaskLabel) -> None:
        """Mark a trial that returned no result as failed in its study."""
        _abandoned(self.pending.pop(label))

    def found(self, family: str, seed: int) -> dict[str, Any] | None:
        """Return the record of a seed that already has all its trials, or `None`."""
        return self.records.get((family, seed))

    def unscored(self, family: str, seed: int) -> str | None:
        """Return why a seed with all its trials has none that scores.

        It returns `None` if it has some, or if it does not have them all yet.
        """
        found = self.records.get((family, seed))
        if found is None or found["ranked"]:
            return None
        count = len(self.studies[family, seed].diverged())
        if count == 1:
            return "its trial diverged"
        return f"its {count} trials diverged"

    def counts(self, family: str, seed: int) -> tuple[int, int]:
        """Return the trials of a seed and those it already has, `(trials, done)`."""
        return self.trials[family], min(self.done[family, seed], self.trials[family])

    def _saved(self, family: str, seed: int) -> dict[str, Any]:
        """Save the record of a seed that already has all its trials, and return it."""
        found = searches.record(self.studies[family, seed], family, seed, self.lean)
        _save(self.door, found, self.lean, self.set_name)
        self.records[family, seed] = found
        return found


def _folder(lean: Lean, set_name: str, family: str) -> Path:
    """Return the folder of a family's search in an information set.

    The lean one if `lean`.
    """
    return paths.searches(lean, set_name) / family


def _study(folder: Path, seed: int) -> Path:
    """Return the file of a seed's study, in a family's folder of a search or a pass."""
    return folder / _STUDY.format(seed=seed)


def _record(folder: Path, seed: int) -> Path:
    """Return the file of what a seed's search chose, in its family's `_folder`."""
    return folder / _RECORD.format(seed=seed)


def _trials(own: int, cap: int | None) -> int:
    """Return the trials of a search at each seed: its `own`, and at most `cap`."""
    return own if cap is None else min(own, cap)


def _abandoned(trial: optuna.Trial) -> None:
    """Mark a trial that returned no result as failed in its study."""
    trial.abandon()


def _save(door: Door, found: dict[str, Any], lean: Lean, set_name: str) -> None:
    """Save the record of a finished search, `found`, whole or not at all."""
    from xai_epf.outside import json

    folder = _folder(lean, set_name, found["family"])
    json.write(door, _record(folder, found["seed"]), found)


def _configurations(found: dict[str, Any] | None, kept: int) -> list[dict[str, Any]]:
    """Return the configurations fitted at a seed, from the best to the worst.

    Each one carries its rank among those fitted. They are the `kept` best different
    ones of the record of the seed's search, `found`, or, with `None`, a single one
    without numbers, that of a family that is not searched.
    """
    if found is None:
        return [{"rank": 0}]
    scores = [one["score"] for one in found["ranked"]]
    # Another point that scores to the last digit like one before it is the same model,
    # as 900 leaves that the rows per leaf leave at 200.
    different = [
        one
        for place, one in enumerate(found["ranked"])
        if one["score"] not in scores[:place]
    ]
    return [
        {
            "rank": rank,
            "numbers": one["numbers"],
            "score": one["score"],
            "trial": one["trial"],
            "trials": found["trials"],
        }
        for rank, one in enumerate(different[:kept])
    ]


def _yes_or_no(question: str) -> bool | None:
    """Ask a yes-or-no question on stderr, and return true for `y` and false for `n`.

    It reads the answer from stdin, in upper or lower case, and asks the question again
    at any other. It returns `None` if the input ends without any answer.
    """
    while True:
        line = sys.asked(question)
        if not line:
            return None
        answer = line.strip().lower()
        if answer in ("y", "n"):
            return answer == "y"
