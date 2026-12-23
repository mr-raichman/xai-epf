"""The command `epf run`, the pass of the protocol of Trebbien et al. (2023).

Searches and fits with a single pool: a seed of a family is fitted as soon as its search
has all the trials, while the other seeds are still being searched.
"""

import datetime as dt

from epf import Refusal, parameters
from epf.outside import json, optuna, os, sys
from epf.run import (
    day_files,
    partition,
    pass_fingerprints,
    searches,
    task_matrices,
)
from epf.shared import counted, families, pass_names, paths
from epf.shared.family_folders import completion, family_files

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

# The end of a cut line.
_MORE = "..."

# Each process that does a unit of a family, on its line.
_WORKER = "·"

# The units of a seed, in the order of their columns: the trials of its search and its
# fits.
_KINDS = ("trial", "fit")

# The files of a search, per seed: Optuna's study and the record of what it chose.
_STUDY = "seed_{seed}.db"
_RECORD = "seed_{seed}.json"

# The file where each process of a pass writes its output, and where the traces of their
# failures go and what the parent says of them: each trial that diverges, each fit that
# stops and each search finished.
_WORKERS_LOG = "workers.log"


def _plan(family):
    """Return how a pass plans a family, its entry of its model's `FAMILIES`."""
    if family == "dnn":
        from epf.run.dnn_plan import FAMILIES
    elif family == "elastic_net":
        from epf.run.elastic_net_plan import FAMILIES
    elif family == "lightgbm":
        from epf.run.lightgbm_plan import FAMILIES
    elif family == "date_probe":
        from epf.run.date_probe import FAMILIES
    elif family == "floor":
        from epf.run.floor_train import FAMILIES
    elif family in families.MODELS["naive"]:
        from epf.run.naive_train import FAMILIES
    else:
        raise KeyError(family)
    return FAMILIES[family]


def _benchmark(family, built, parts):
    """Return the fitted model of a comparison benchmark, which explains nothing."""
    if family == "floor":
        from epf.run import floor_train

        return floor_train.fitted(built.hourly[0], built.actual, parts)
    from epf.run import naive_train

    return naive_train.fitted(family, built.price, built.actual, parts)


def _explained(family, built, parts, explained, seed, configuration):
    """Return the fitted model of a configuration, with the days `explained` explained.

    It predicts in price. The interactions are those of the tree's best configuration
    of the seed alone.
    """
    numbers, information_set = configuration["numbers"], built.information
    X, y = built.hourly
    if family == "dnn":
        from epf.run import dnn_train

        fitted = dnn_train.fitted(
            *built.daily, parts, explained, seed, numbers, information_set
        )
    elif family == "elastic_net":
        from epf.run import elastic_net_train

        fitted = elastic_net_train.fitted(
            X, y, parts, explained, numbers, information_set
        )
    else:
        from epf.run import attribution
        from epf.shared.groups.column_group import groups

        named = groups(X.columns, information_set)
        with_interactions = configuration["rank"] == 0
        if family == "date_probe":
            from epf.run.date_probe import with_counter

            X, named = with_counter(X, named)
            with_interactions = False
        fitted = attribution.fitted(
            X, y, named, parts, explained, seed, numbers, with_interactions
        )
    return _priced(fitted, built, parts.test)


def _priced(fitted, built, days):
    """Return a fitted model predicting in price, if the matrices have a reference.

    `days` are the test days, each one with its 24 hours in order in the prediction of
    `fitted`, the distance to the reference of its day. The prediction in price is the
    sum, the actual price that of the matrices, `built`, and the fitted model saves the
    reference of each row. Without a reference, it returns `fitted` as it is.
    """
    import numpy as np

    from epf.shared.calendar.hours_per_day import HOURS_PER_DAY

    if built.reference is None:
        return fitted
    reference = np.repeat(built.reference.loc[days].to_numpy(), HOURS_PER_DAY)
    return fitted._replace(
        predicted=reference + np.asarray(fitted.predicted, dtype=np.float64),
        actual=built.actual.loc[days].to_numpy().ravel(),
        arrays=fitted.arrays | {"reference": reference},
    )


def _plans(chosen, values):
    """Return how each chosen family is planned, and the families that are searched.

    Of each family, its entry of `FAMILIES` and how many configurations it keeps of each
    seed, with `values`, the values of `parameters.chosen`. Those that are searched are
    the searches each family that keeps any reads, in the order of the searches: the
    date probe has the tree searched.
    """
    plans = {family: _plan(family) for family in chosen}
    kept = {
        family: values["BEST"] if plan["kept"] == "BEST" else plan["kept"]
        for family, plan in plans.items()
    }
    searched = [
        name
        for name in families.EVERY
        if any(
            kept[family] and plans[family]["searched_as"] == name for family in chosen
        )
    ]
    return plans, kept, searched


def _otherwise(where, lean, fingerprints):
    """Return how a pass that cannot be continued was begun, or `None`.

    It cannot be continued if other matrices or other libraries began it, because its
    families could not be compared, nor a lean one begun with a variant other than the
    current one, `lean`, which would mix the values of two in it. Different code does
    not prevent it: if the change is one of method, and not a comment, a figure or a
    flow already made, whoever continues it must know it.
    """
    differ, begun = set(), set()
    for path in sorted(where.glob(f"*/{family_files.FAMILY_RECORD}")):
        made = json.read(path)
        differ |= {
            name
            for name in pass_fingerprints.DIFFERENT
            if name != "code" and made.get(name) != fingerprints[name]
        }
        begun.add(made.get("lean"))
    if differ:
        then = [
            pass_fingerprints.DIFFERENT[name]
            for name in pass_fingerprints.DIFFERENT
            if name in differ
        ]
        return f"was begun with {' and '.join(then)}"
    variants = sorted(map(str, begun - {lean}))
    if variants:
        return f'was begun with "{parameters.flag(variants[0])}"'
    return None


def _other_code(where, fingerprints):
    """Say whether some family of a pass was begun with different code."""
    return any(
        json.read(path).get("code") != fingerprints["code"]
        for path in where.glob(f"*/{family_files.FAMILY_RECORD}")
    )


def _progress(where, values, readable):
    """Return how far each family of a pass has got, as the pass's block does.

    Of each family of `readable`, those the pass's matrices let be fitted, the finished
    seeds and the fits it has of all those of its plan, with `values`, the values of
    `parameters.chosen` it was begun with: a seed without a plan has as many as it will
    keep, and a family that has no record yet, all to do.
    """
    plans, kept, _ = _plans(families.EVERY, values)
    columns = {}
    for family in readable:
        recorded = completion.recorded(where / family) or {}
        absent = completion.missing(where / family) if recorded else {}
        # A family that is not searched fits a single one, without numbers.
        planned = 1
        if kept[family]:
            searcher = _searcher_of(plans[family]["searched_as"])
            planned = min(kept[family], _trials(searcher, values["TRIALS"]))
        done = fits = 0
        for seed in values["SEEDS"]:
            configured = recorded.get(seed)
            if configured is None:
                fits += planned
                continue
            fits += len(configured)
            done += len(configured) - len(absent.get(seed, []))
        seeds = sum(seed in recorded and seed not in absent for seed in values["SEEDS"])
        columns[family] = [
            (seeds, len(values["SEEDS"]), "seed"),
            None,
            (done, fits, "fit"),
        ]
    return list(_aligned(columns).values())


def _on_disk(lean, values, searched, matrices, fingerprints):
    """Return what a new pass would replace: of each thing, the paths and a line.

    It is everything in the folder of the passes of the kind, and each study the pass
    would open, of the families of `searched` at the seeds of `values`, the values of
    `parameters.chosen`, that was made otherwise, with its record. A pass that could be
    continued says how far each family has got, and whether it was begun with different
    code, and one that could not, why. It reads the studies that are there and creates
    none. `matrices` and `fingerprints` are the pass's, and the passes and the studies,
    those of its information set.
    """
    found = []
    set_name = matrices.information.name
    readable, _ = _readable(families.EVERY, matrices)
    named = pass_names.named_runs(lean, set_name)
    runs = paths.runs(lean, set_name)
    for path in sorted(runs.iterdir()) if runs.exists() else []:
        shown = paths.relative(path) + ("/" if path.is_dir() else "")
        if path not in named:
            count = ""
            if path.is_dir():
                files = sum(one.is_file() for one in path.rglob("*"))
                count = counted.counted(files, "file", "files") + ", "
            found.append(([path], f"{shown}: {count}is not a pass"))
            continue
        otherwise = _otherwise(path, lean, fingerprints)
        if otherwise is not None:
            found.append(([path], f"The pass {path.name} {otherwise}"))
            continue
        if _other_code(path, fingerprints):
            shown += ", begun with different code"
        found.append(([path], "\n".join([shown, *_progress(path, values, readable)])))
    for family in searched:
        searcher = _searcher_of(family)
        X, _ = getattr(matrices, searcher.matrix)
        folder = _folder(lean, set_name, family)
        for seed in values["SEEDS"]:
            store = folder / _STUDY.format(seed=seed)
            study = _stored(store, family, seed)
            if study is None:
                continue
            why = searches.made_otherwise(
                study,
                X.columns,
                matrices,
                seed,
                searcher,
                fingerprints["matrices"],
            )
            if why is None:
                continue
            kept = folder / _RECORD.format(seed=seed)
            found.append(
                (
                    [store] + ([kept] if kept.exists() else []),
                    (
                        f"{paths.relative(store)}: "
                        f"{counted.counted(study.count(), 'trial', 'trials')}, "
                        f"made {why}"
                    ),
                )
            )
    return found


def _replaced(found, lean, set_name):
    """Delete each path of `found`, once seen to be all of the kind and of the set.

    The kind is `lean`, and the set, the information set `set_name`. Before deleting
    any, it fails if one is not there or is not in the folder of the passes or of the
    searches of the kind and of the set: it never deletes anything from outside.
    """
    import shutil

    roots = (paths.runs(lean, set_name), paths.searches(lean, set_name))
    every = [path for held, _ in found for path in held]
    for path in every:
        if not path.exists() or not any(path.is_relative_to(root) for root in roots):
            raise ValueError(
                f"{paths.relative(path)} is no longer there, or is not in the folder "
                "of the passes or of the searches of the kind"
            )
    for path in every:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()


def _where(lean, values, chosen, searched, matrices, fingerprints, answer):
    """Return where the pass is made: a new one of today, or the kind's one continued.

    The passes and the studies are those of the information set of `matrices`. With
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
    from epf import Declined

    set_name = matrices.information.name
    found = _on_disk(lean, values, searched, matrices, fingerprints)
    if not found:
        return pass_names.next_run(lean, set_name, dt.datetime.now().astimezone())
    sys.tell("\n\n".join(line for _, line in found) + "\n")
    flag = f"--{answer}" if answer else None
    if flag is None and not sys.interactive():
        raise Refusal(
            "without a terminal, whether what is on disk is replaced cannot be asked"
        )
    replaced = _answered("Replace what is on disk? [y/n] ", flag, answer == "replace")
    if replaced:
        _replaced(found, lean, set_name)
        return pass_names.next_run(lean, set_name, dt.datetime.now().astimezone())
    latest = _continuable(lean, set_name, chosen, fingerprints)
    if latest is None:
        raise Declined
    other = " with different code" if _other_code(latest, fingerprints) else ""
    if not _answered(
        f"Continue the pass {latest.name}{other}? [y/n] ", flag, answer == "continue"
    ):
        raise Declined
    return latest


def _answered(question, flag, given):
    """Return the answer to a yes-or-no question, and leave a blank line.

    With the option `flag`, the answer is `given`, which is written after the question
    instead of asking it; without it, `None`, it is asked. It refuses the input ending
    without any answer.
    """
    if flag is not None:
        sys.tell(f"{question}{'y' if given else 'n'} ({flag})")
        answer = given
    else:
        answer = _yes_or_no(question)
        if answer is None:
            raise Refusal("no answer, what is on disk is kept")
    sys.tell("")
    return answer


def _continuable(lean, set_name, chosen, fingerprints):
    """Return the kind's and the information set's last pass if it can be continued.

    If not, `None`. It cannot be continued if there is none, if all the families of
    `chosen`, the chosen ones, are complete in it, or if it was begun otherwise, as
    `_otherwise` says.
    """
    named = pass_names.named_runs(lean, set_name)
    if not named:
        return None
    latest = named[-1]
    if all(completion.complete(latest / family) for family in chosen):
        return None
    if _otherwise(latest, lean, fingerprints):
        return None
    return latest


def _readable(chosen, matrices):
    """Return the families of `chosen` that can be fitted with some matrices.

    A family that declares the columns it reads, `reads`, is not fitted if the hourly
    matrix of `matrices` lacks any of them. It also returns a line for each one that
    cannot, which says so.
    """
    columns = set(matrices.hourly[0].columns)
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


def _said(deleted):
    """Return the lines that say the deleted days of the period, `deleted`.

    First how many they are, and how many weeks of how many; then, a line per stretch of
    consecutive days with the same reason.
    """
    from epf.parameters import DEVELOPMENT
    from epf.run.deletion_reasons import NO_WHOLE_WEEK, WEEK
    from epf.shared.calendar.days_per_week import DAYS_PER_WEEK

    days = (DEVELOPMENT[1] - DEVELOPMENT[0]).days + 1
    weeks = sum(why != NO_WHOLE_WEEK for why in deleted.values()) // DAYS_PER_WEEK
    gone = counted.counted(len(deleted), "deleted day", "deleted days")
    of_them = counted.counted(weeks, "week", "weeks")
    lines = [f"{gone} of the period, {of_them} of {days // DAYS_PER_WEEK}"]
    stretches = []
    for day, why in deleted.items():
        if stretches and stretches[-1][2] == why and (day - stretches[-1][1]).days == 1:
            stretches[-1][1] = day
        else:
            stretches.append([day, day, why])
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


def _fit(family, folder, seed, configuration, explained_days, fingerprints, set_name):
    """Fit, score and save a configuration of a family in a seed, a task of `pool`.

    It fits it with the matrices of the information set `set_name`, and explains the
    first `explained_days` test days, all with `None`, of a family that is no
    benchmark. It returns how many seconds it took, how the fit stopped, `None` of one
    that does not stop, and when it began, in local time with its difference from UTC.
    It refuses code, matrices or libraries that are not those of `fingerprints`, the
    fingerprints the pass was begun or continued with.
    """
    import time

    from epf.run.record import save_model

    built = task_matrices.built_for(set_name, fingerprints)
    # With the difference from UTC, because local time alone repeats when the clock goes
    # back in October.
    started = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    clock = time.time()
    parts = partition.partition(built, seed)
    if _plan(family)["benchmark"]:
        explained, fitted = None, _benchmark(family, built, parts)
    else:
        explained = parts.test[:explained_days]
        fitted = _explained(family, built, parts, explained, seed, configuration)
    rank = configuration["rank"]
    path = folder / family_files.MODEL.format(seed=seed, rank=rank)
    save_model(path, parts, explained, fitted, rank)
    return time.time() - clock, fitted.said, started


def _ordered(by_seed):
    """Return a dictionary of seeds, written as text, in seed order."""
    return dict(sorted(by_seed.items(), key=lambda item: int(item[0])))


def _planned(folder, seed, configurations):
    """Save in a family's record the plan of a seed, which no longer changes."""
    path = folder / family_files.FAMILY_RECORD
    found = json.read(path)
    found["configurations"][str(seed)] = configurations
    found["configurations"] = _ordered(found["configurations"])
    json.write(path, found)


def _timed(folder, seed, rank, seconds, code, started, load):
    """Save in a family's record the time, the code and the load of a fit.

    The seconds, the code, `code`, when it began, `started`, and the machine's load when
    it returned, `load`, each beside those of the other fits, by seed and rank.
    """
    path = folder / family_files.FAMILY_RECORD
    found = json.read(path)
    # The record of a pass begun before they were saved.
    for field in ("codes", "started", "load"):
        found.setdefault(field, {})
    for field, value in (
        ("seconds", round(seconds, 1)),
        ("codes", code),
        ("started", started),
        ("load", load),
    ):
        ranks = found[field].setdefault(str(seed), {})
        ranks[str(rank)] = value
        found[field][str(seed)] = _ordered(ranks)
        found[field] = _ordered(found[field])
    json.write(path, found)


class _Run:
    """A pass: the plans of the chosen families, their search and the queue of fits.

    It gives the pool the tasks family by family, and the plan of a seed of a searched
    family when its search has all the trials.
    """

    def __init__(self, where, lean, values, chosen, fingerprints, matrices):
        """Open the search, write the pass to `where` and make each plan it already can.

        `lean` is the lean variant, `values` the values of `parameters.chosen`,
        `chosen` the chosen families, and `fingerprints` and `matrices` the pass's. The
        search refuses before anything of the pass is written. It writes the record of
        each family that has none yet, and the block is shown from here.
        """
        from epf.shared.information_sets import information

        self.where, self.values, self.chosen = where, values, chosen
        self.fingerprints = fingerprints
        self.set_name = matrices.information.name
        continued = where.exists()
        self.plans, self.kept, self.searched = _plans(chosen, values)
        self.searching = _Search(
            lean,
            self.searched,
            values["SEEDS"],
            values["TRIALS"],
            matrices,
            fingerprints,
            where / _WORKERS_LOG,
        )
        where.mkdir(parents=True, exist_ok=True)
        day_files.write(matrices, where)
        # The trials are those of the search, which carries each configuration.
        written = {name: value for name, value in values.items() if name != "TRIALS"}
        for family in chosen:
            if completion.recorded(where / family) is None:
                json.write(
                    where / family / family_files.FAMILY_RECORD,
                    {
                        "family": family,
                        "lean": lean,
                        **fingerprints,
                        "fixed": self.plans[family]["fixed"],
                        **{
                            name: self.plans[family][name]
                            for name in _COPIED
                            if name in self.plans[family]
                        },
                        "configurations": {},
                        "seconds": {},
                        "codes": {},
                        "started": {},
                        "load": {},
                        "information": information.recorded(matrices.information),
                        "gap": matrices.information.gap,
                        "deleted": matrices.deleted,
                        "settings": written,
                    },
                )
        for family in chosen:
            recorded = completion.recorded(where / family)
            for seed in values["SEEDS"]:
                if seed not in recorded:
                    self.planned(family, seed)
        recorded = {family: completion.recorded(where / family) for family in chosen}
        missing = {family: completion.missing(where / family) for family in chosen}
        self.block = _Block(
            f"{'Continuing pass' if continued else 'Pass'} {where.name}",
            {
                family: {
                    seed: self._units(family, seed, recorded, missing)
                    for seed in values["SEEDS"]
                }
                for family in families.EVERY
                if family in chosen or family in self.searched
            },
        )
        for name in self.searched:
            for seed in values["SEEDS"]:
                why = self.searching.unscored(name, seed)
                if why is not None:
                    self.block.stop(name, seed, why)
        # Each planned fit missing, in the order of the families, of the seeds and of
        # the ranks; that of a seed just searched is added to it at the end.
        self.queue = [
            (family, seed, configuration)
            for family in chosen
            for seed, absent in missing[family].items()
            for configuration in absent
        ]

    def planned(self, family, seed):
        """Make, save and return the plan of a seed of a family, or `None` if it cannot.

        It cannot while the search of the seed the family reads is not finished, nor if,
        once finished, it has no trial that scores. Of a searched family, it first
        copies the seed's study to the pass, into the folder of the family that made it,
        if it is not there yet.
        """
        from epf.run import study_copy

        made = None
        if self.kept[family]:
            searched_as = self.plans[family]["searched_as"]
            made = self.searching.found(searched_as, seed)
            if made is None or not made["ranked"]:
                return None
            # Before the plan: a continued pass does not make a seed's again, and a stop
            # between the two would leave it without a copy.
            study_copy.copied(
                self.searching.store(searched_as, seed),
                self.where / searched_as / _STUDY.format(seed=seed),
            )
        configured = _configurations(made, self.kept[family])
        _planned(self.where / family, seed, configured)
        return configured

    def _units(self, family, seed, recorded, missing):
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
                trials = self.searching.trials.get(
                    self.plans[family]["searched_as"], self.kept[family]
                )
                found["fit"] = (min(self.kept[family], trials), 0)
            else:
                absent = missing[family].get(seed, [])
                found["fit"] = (len(configured), len(configured) - len(absent))
        return found

    def tasks(self):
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

    def _next(self):
        """Return the next task of `tasks`, or `None` if none is ready."""
        for family in families.EVERY:
            if family not in self.chosen and family not in self.searched:
                continue
            for seed in self.values["SEEDS"]:
                if self.block.stopped(family, seed):
                    continue
                if family in self.searched:
                    task = self.searching.ask(family, seed)
                    if task is not None:
                        return task
                for position, (other, number, configuration) in enumerate(self.queue):
                    if (other, number) == (family, seed):
                        del self.queue[position]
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
        return None

    def returned(self, label, result):
        """Save what a task returns, a fit or a trial.

        Of a fit, the seconds, the code that made it, when it began and the machine's
        load when it returns, and how it stopped, to the file of the processes. When
        with the trial the seed's search is finished, it plans each chosen family that
        reads it, and puts its fits in the queue.
        """
        family, seed, kind, rank = label
        if kind == "fit":
            seconds, said, started = result
            _timed(
                self.where / family,
                seed,
                rank,
                seconds,
                self.fingerprints["code"],
                started,
                os.machine_load(),
            )
            if said is not None:
                with open(self.where / _WORKERS_LOG, "a", encoding="utf-8") as log:
                    log.write(f"{family} seed {seed} fit {rank}: {said}\n")
            return
        if self.searching.returned(label, result) is None:
            return
        why = self.searching.unscored(family, seed)
        if why is not None:
            self.block.stop(family, seed, why)
            return
        for other in self.chosen:
            if (
                self.kept[other]
                and self.plans[other]["searched_as"] == family
                and seed not in completion.recorded(self.where / other)
            ):
                configured = self.planned(other, seed)
                self.block.plan(other, seed, len(configured))
                self.queue.extend((other, seed, one) for one in configured)

    def failed(self, label):
        """Mark a trial that returned no result as failed in the search."""
        if label[2] == "trial":
            self.searching.failed(label)

    def undone(self):
        """Return the chosen families that are not complete, in order."""
        return [
            family
            for family in self.chosen
            if not completion.complete(self.where / family)
        ]


def main(arguments):
    """Make a pass, the command `epf run`.

    Before writing anything, it asks whether what is on disk is replaced or continued,
    as `_where` says, a pass begun with different code too, and says the deleted days of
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
    from epf.parameters import THREADS, WORKERS
    from epf.run import matrix, pool
    from epf.shared import figures, tables
    from epf.shared.information_sets import resolved_set

    values = parameters.chosen(arguments.lean, _READ)
    information_set = resolved_set.resolved(arguments.set_name)
    matrices = matrix.matrices(day_files.series(), information_set)
    chosen, skipped = _readable(_named(arguments.family), matrices)
    if not chosen:
        raise Refusal(f"no chosen family can be fitted with {information_set.name}")
    fingerprints = pass_fingerprints.fingerprints(matrices)
    searched = _plans(chosen, values)[2]
    where = _where(
        arguments.lean,
        values,
        chosen,
        searched,
        matrices,
        fingerprints,
        arguments.answer,
    )
    said = (_said(matrices.deleted) if matrices.deleted else []) + skipped
    if said:
        sys.tell("\n".join(said) + "\n")
    run = _Run(where, arguments.lean, values, chosen, fingerprints, matrices)
    bugs = []
    pool.done(
        run.tasks(),
        WORKERS,
        THREADS,
        where / _WORKERS_LOG,
        run.block,
        run.returned,
        run.failed,
        bugs.append,
    )
    if run.block.failed:
        tables.write_main(where)
        seeds = _counted_failed(run.block.failed, families.EVERY)
        log = paths.relative(where / _WORKERS_LOG)
        unfinished = f"the pass {where.name} is not finished: {seeds}; read {log}"
        if bugs:
            bugs[0].add_note(unfinished)
            raise bugs[0]
        raise Refusal(unfinished)
    undone = run.undone()
    if undone:
        tables.write_main(where)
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
    figures.draw(where)


def _named(names):
    """Return the families `names` says, in order.

    All if `names` is `None`, and none if none is there. A model says all its families,
    and where a model and a family are named the same, the name is the model's:
    `lightgbm` means the tree and its date probe. It refuses a name that is no family
    and no model.
    """
    from epf.shared.families import EVERY, MODELS, in_order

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


def _cut(line, columns):
    """Return the first row of `line` cut at `columns` columns.

    If it takes anything out, it ends with `_MORE`. With 0 columns, which is how a
    terminal that does not say its width answers, it does not cut it for length.
    """
    first, newline, _ = line.partition("\n")
    # A column of margin: some terminals break the line that reaches it.
    room = columns - 1 if columns else len(first) + len(_MORE)
    if len(first) <= room and not newline:
        return first
    return first[: max(room - len(_MORE), 0)] + _MORE


def _word(word, total):
    """Return `word` in singular for a single unit, and in plural for the rest."""
    return word if total == 1 else f"{word}s"


def _tally(done, total, word, digits=0):
    """Return `3/10 seeds`, with the digits of each number at `digits`."""
    return f"{done:>{digits}}/{total:<{digits}} {_word(word, total)}"


def _counted_failed(failed, order):
    """Return `2 seeds failed, the first lightgbm seed 3`.

    `failed` are the failed seeds, `(family, seed)`, and the first is in the order of
    the families, `order`.
    """
    family, seed = min(failed, key=lambda one: (order.index(one[0]), one[1]))
    return counted.with_first(
        len(failed), "seed failed", "seeds failed", f"{family} seed {seed}"
    )


def _aligned(columns):
    """Return the line of counts of each family, aligned with the others, by the name.

    `columns` gives of each family, in order, the count of its seeds and that of each
    kind of `_KINDS`, `(done, total, word)`, or `None` that of a kind it does not do:
    `floor  2/2 seeds    2/2 fits`.
    """
    width = max(len(family) for family in columns)
    # Each column some family has.
    shown = [
        _column(counts) for counts in zip(*columns.values(), strict=True) if any(counts)
    ]
    return {
        family: f"{family:<{width}}  {'    '.join(texts)}".rstrip()
        for family, texts in zip(columns, zip(*shown, strict=True), strict=True)
    }


def _column(counts):
    """Return the text of each count of a column, all as wide and their digits aligned.

    The text of a count that is `None` is blank.
    """
    digits = max(len(str(count[1])) for count in counts if count)
    texts = [_tally(*count, digits) if count else "" for count in counts]
    width = max(map(len, texts))
    return [f"{text:<{width}}" for text in texts]


class _Block:
    """The block of a pass, which writes to stderr.

    `title` goes on the first line, and below it, each seed that fails, whole; the block
    that is written again is the families' lines. `planned` are the seeds of each
    family, each with a pair `(units, done)` per kind of `_KINDS`, without what the
    family does not do: the trials of a family that is searched, the fits of one that is
    fitted. `failed` are the failed seeds, `(family, seed)`, in the order in which they
    failed.
    """

    def __init__(self, title, planned):
        from epf.shared.terminal import live

        self.title = title
        self.units = {
            family: {
                seed: {kind: units for kind, (units, _) in kinds.items()}
                for seed, kinds in seeds.items()
            }
            for family, seeds in planned.items()
        }
        self.done = {
            family: {
                seed: {kind: done for kind, (_, done) in kinds.items()}
                for seed, kinds in seeds.items()
            }
            for family, seeds in planned.items()
        }
        self.working = dict.fromkeys(planned, 0)
        self.failed = []
        self.live = live()
        self.shown = 0
        sys.write(f"{title}\n\n")
        self._draw()

    def start(self, family):
        """Count a process that begins a unit of a family."""
        self.working[family] += 1
        self._draw()

    def advance(self, family, seed, kind):
        """Count a finished unit of a seed, and the seed when it is its last.

        `kind` is the unit's kind, from `_KINDS`. Outside a terminal, only the finished
        seed is seen.
        """
        self.working[family] -= 1
        self.done[family][seed][kind] += 1
        self._draw()
        last = kind == self._last(family, seed) and self._finished(family, seed)
        if last and not self.live:
            sys.write(f"{family}: {self._count(family)}\n")

    def plan(self, family, seed, units):
        """Put a seed's fits when its plan is made, `units`."""
        self.units[family][seed]["fit"] = units
        self._draw()

    def fail(self, family, seed, message):
        """Count a failed unit and, the first time, the seed and its message.

        The units of the seed that were already being done can fail too.
        """
        self.working[family] -= 1
        self.stop(family, seed, message)

    def stop(self, family, seed, message):
        """Count a failed seed, the first time, with its message."""
        if not self.stopped(family, seed):
            self.failed.append((family, seed))
            # Above the families, and no longer written again: it can take as many rows
            # there as it needs.
            line = f"error: {family} seed {seed} failed: {message}\n"
            sys.write(self._erased() + line)
            self.shown = 0
        self._draw()

    def stopped(self, family, seed):
        """Say whether a seed has failed, and no other unit of it is to be done."""
        return (family, seed) in self.failed

    def close(self):
        """Leave the final state, with the lines whole in a terminal.

        No process does anything in it: either they have finished, or a Ctrl+C has
        stopped them.
        """
        self.working = dict.fromkeys(self.working, 0)
        if self.live:
            # Whole, as they are not written again.
            self._put(self._lines())

    def _last(self, family, seed):
        """Return the kind of the unit a seed ends with.

        They are the fits, and the trials of a family that is searched only for another.
        """
        return "fit" if "fit" in self.units[family][seed] else "trial"

    def _finished(self, family, seed):
        last = self._last(family, seed)
        return self.done[family][seed][last] >= self.units[family][seed][last]

    def _columns(self, family):
        """Return the count of a family's seeds and that of each kind of `_KINDS`.

        Each one is `(done, total, word)`, and that of a kind the family does not do,
        `None`.
        """
        seeds = self.units[family]
        finished = sum(self._finished(family, seed) for seed in seeds)
        return [
            (finished, len(seeds), "seed"),
            *(self._made(family, kind) for kind in _KINDS),
        ]

    def _made(self, family, kind):
        """Return the count of a family's units of a kind, as `_columns` says."""
        seeds = self.units[family]
        if not any(kind in units for units in seeds.values()):
            return None
        done = sum(self.done[family][seed][kind] for seed in seeds)
        return done, sum(units[kind] for units in seeds.values()), kind

    def _count(self, family):
        """Return `3/10 seeds    212/500 trials    3/10 fits` of a family."""
        return "    ".join(
            _tally(*column) for column in self._columns(family) if column
        )

    def _lines(self):
        counts = _aligned({family: self._columns(family) for family in self.units})
        # The lines are not the same width.
        longest = max(len(count) for count in counts.values())
        # Apart from the failures above.
        return ([""] if self.failed else []) + [
            self._line(family, count, longest) for family, count in counts.items()
        ]

    def _line(self, family, count, longest):
        """Return the line of a family: its count, who works on it and what failed.

        The processes stand in one column, past the `longest` count.
        """
        working = _WORKER * self.working[family]
        line = f"{count:<{longest}}    {working}" if working else count
        failed = sum(one == family for one, _ in self.failed)
        return f"{line}, {failed} failed" if failed else line

    def _draw(self) -> None:
        """Write the block again in its place, each line cut at one row.

        Outside a terminal it writes nothing.
        """
        if not self.live:
            return
        # A line that broke into two rows would make the cursor go up too little, and a
        # block taller than the screen cannot be written again.
        columns = sys.stderr_measured(os.terminal_columns)
        self._put([_cut(line, columns) for line in self._lines()])

    def _put(self, lines: list[str]) -> None:
        """Write `lines` in the place of the written block."""
        sys.write(self._erased() + "\n".join(lines) + "\n")
        self.shown = len(lines)

    def _erased(self):
        """Return what raises the cursor to the written block's start and erases it."""
        from epf.shared.terminal import ERASE_BELOW, UP

        return UP.format(self.shown) + "\r" + ERASE_BELOW if self.shown else ""


def _searcher_of(family):
    """Return the `SEARCH` of the model of a searched family."""
    if family == "dnn":
        from epf.run.dnn_search import SEARCH
    elif family == "elastic_net":
        from epf.run.elastic_net_search import SEARCH
    elif family == "lightgbm":
        from epf.run.lightgbm_search import SEARCH
    else:
        raise KeyError(family)
    return SEARCH


def _trial(family, seed, drawn, fingerprints, set_name):
    """Fit the values of a trial of a family in a seed, a task of `pool`.

    It returns the numbers, the score and where the fit stopped. It refuses code,
    matrices or libraries that are not those of `fingerprints`, the fingerprints the
    pass was begun or continued with, the matrices those of the information set
    `set_name`.
    """
    built = task_matrices.built_for(set_name, fingerprints)
    X, y = getattr(built, _searcher_of(family).matrix)
    return _tried(family, drawn, X, y, partition.partition(built, seed), seed)


class _Search:
    """The search of a pass: the study of each family that is searched, at each seed.

    It carries the requested trials that have not returned yet and the record of each
    seed that already has all its trials.
    """

    def __init__(self, lean, searched, seeds, trials, built, fingerprints, log):
        """Open the study of each family of `searched` at each seed of `seeds`.

        The trials of each seed are the family's, and at most `trials`, if it is not
        `None`. `built` and `fingerprints` are the pass's matrices and fingerprints, and
        `log`, the file of its processes, where each trial that diverges and each search
        finished go. The studies are those of the matrices' information set. It refuses
        a study made otherwise before saving any record, and saves that of each seed
        that already has all its trials.
        """
        # In the parent, each study it creates would be a line of Optuna's above the
        # block.
        optuna.quiet()
        self.lean, self.fingerprints = lean, fingerprints
        self.set_name = built.information.name
        self.log = log
        self.trials, self.studies = {}, {}
        for family in searched:
            searcher = _searcher_of(family)
            self.trials[family] = _trials(searcher, trials)
            X, _ = getattr(built, searcher.matrix)
            _folder(lean, self.set_name, family).mkdir(parents=True, exist_ok=True)
            for seed in seeds:
                self.studies[family, seed] = searches.opened(
                    self.store(family, seed),
                    family,
                    searcher,
                    seed,
                    X.columns,
                    built,
                    fingerprints["matrices"],
                )
        # The trials each seed has, and the trial requested by each task that has not
        # returned yet. A trial that diverges counts there, as in the search of Marcjasz
        # et al. (2023), where Optuna's `optimize` counts it among its own, and no other
        # is requested in its place.
        self.done = {
            key: len(study.completed()) + len(study.diverged())
            for key, study in self.studies.items()
        }
        self.pending = {}
        # The trials of a wave requested from Optuna that have not been given yet. They
        # do not count as pending: those of a failed seed are never given, and the pass
        # would not end.
        self.queued = {key: [] for key in self.studies}
        self.records = {}
        for family, seed in self.studies:
            if self.done[family, seed] >= self.trials[family]:
                self._saved(family, seed)

    def ask(self, family, seed):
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
            queued += [_asked(study, searcher) for _ in range(min(wave, left))]
        trial, drawn = queued.pop(0)
        label = (family, seed, "trial", trial.number)
        self.pending[label] = trial
        return label, _trial, (family, seed, drawn, self.fingerprints, self.set_name)

    def store(self, family, seed):
        """Return the file of a family's study in a seed."""
        folder = _folder(self.lean, self.set_name, family)
        return folder / _STUDY.format(seed=seed)

    def in_flight(self):
        """Say whether some requested trial has not returned yet."""
        return bool(self.pending)

    def returned(self, label, result):
        """Save in its study what a trial returns.

        `result` is what it returns, the numbers, the score and where the fit stopped.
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
            self._logged(f"{family} seed {seed} trial {number} diverged: {score}")
        self.done[family, seed] += 1
        if self.done[family, seed] < self.trials[family]:
            return None
        trials = self.trials[family]
        self._logged(
            f"{family} seed {seed}: search finished with "
            + ("its trial" if trials == 1 else f"its {trials} trials")
        )
        return self._saved(family, seed)

    def failed(self, label):
        """Mark a trial that returned no result as failed in its study."""
        _abandoned(self.pending.pop(label))

    def found(self, family, seed):
        """Return the record of a seed that already has all its trials, or `None`."""
        return self.records.get((family, seed))

    def unscored(self, family, seed):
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

    def counts(self, family, seed):
        """Return the trials of a seed and those it already has, `(trials, done)`."""
        return self.trials[family], min(self.done[family, seed], self.trials[family])

    def _logged(self, line):
        """Add a line to the file of the pass's processes."""
        with open(self.log, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def _saved(self, family, seed):
        """Save the record of a seed that already has all its trials, and return it."""
        found = searches.record(self.studies[family, seed], family, seed, self.lean)
        _save(found, self.lean, self.set_name)
        self.records[family, seed] = found
        return found


def _folder(lean, set_name, family):
    """Return the folder of a family's search in an information set.

    The lean one if `lean`.
    """
    return paths.searches(lean, set_name) / family


def _trials(searcher, cap):
    """Return the trials of a searcher's search at each seed.

    They are all the points of its grid, `grid`, or, without one, its `trials`; and at
    most `cap`, if it is not `None`.
    """
    import math

    if searcher.grid is None:
        own = searcher.trials
    else:
        own = math.prod(len(values) for values in searcher.grid.values())
    return own if cap is None else min(own, cap)


def _stored(store, family, seed):
    """Return the study of a family in a seed that is in `store`, or `None`.

    It never creates it: without the file, it returns `None`.
    """
    if not store.exists():
        return None
    return optuna.loaded(store, family, seed)


def _asked(study, searcher):
    """Return a trial asked of the study, with the values the searcher draws from it."""
    trial = study.ask()
    return trial, searcher.drawn(trial)


def _tried(family, drawn, X, y, parts, seed):
    """Fit the values of a trial, `drawn`, and return its numbers and the score.

    It is fitted with the training rows of `parts` and scored on the validation ones,
    and the matrix gives it no other. The numbers are the values in the form in which
    the fit takes them. It also returns where the fit stopped, what the study saves of
    it.
    """
    training, validating = X.index.isin(parts.training), X.index.isin(parts.validation)
    train, validate = (X[training], y[training]), (X[validating], y[validating])
    if family == "dnn":
        from epf.run import dnn_search

        return dnn_search.tried(drawn, train, validate, seed)
    if family == "elastic_net":
        from epf.run import elastic_net_search

        return elastic_net_search.tried(drawn, train, validate)
    if family == "lightgbm":
        from epf.run import lightgbm_search

        return lightgbm_search.tried(drawn, train, validate, seed)
    raise KeyError(family)


def _abandoned(trial):
    """Mark a trial that returned no result as failed in its study."""
    trial.abandon()


def _save(found, lean, set_name):
    """Save the record of a finished search, `found`, whole or not at all."""
    json.write(
        _folder(lean, set_name, found["family"]) / _RECORD.format(seed=found["seed"]),
        found,
    )


def _configurations(found, kept):
    """Return the configurations fitted at a seed, from the best to the worst.

    Each one carries its rank among those fitted. They are the `kept` best different
    ones of the record of the seed's search, `found`, or, with `kept` zero, a single one
    without numbers, that of a family that is not searched.
    """
    if not kept:
        return [{"rank": 0}]
    chosen = []
    for one in found["ranked"]:
        # Another point that scores to the last digit like a kept one is the same model,
        # as 900 leaves that the rows per leaf leave at 200.
        if len(chosen) < kept and all(
            one["score"] != other["score"] for other in chosen
        ):
            chosen.append(one)
    return [
        {
            "rank": rank,
            "numbers": one["numbers"],
            "score": one["score"],
            "trial": one["trial"],
            "trials": found["trials"],
        }
        for rank, one in enumerate(chosen)
    ]


def _yes_or_no(question):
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
