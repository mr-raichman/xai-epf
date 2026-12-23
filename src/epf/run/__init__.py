"""La comanda `epf run`, la passada del protocol de Trebbien et al. (2023).

Cerca i ajusta amb un sol pool: una seed d'una família s'ajusta tan bon punt la seva
cerca té tots els trials, mentre les altres seeds encara es cerquen.
"""

import datetime

from epf import Refusal, parameters
from epf.shared.family_folders import completion, family_files
from epf.shared import families, pass_names, paths
from epf.run import day_files, pass_fingerprints, searches, task_matrices
from epf.outside import json, optuna, os, sys

# Els valors que una passada llegeix de `parameters.chosen`, els únics que una variant
# d'assaig pot canviar; la resta s'importen on es fan servir.
_READ = ("SEEDS", "TRIALS", "BEST", "EXPLAINED_DAYS")

# El que les taules i les figures de la passada llegeixen d'una família, que el seu
# registre copia de `FAMILIES`: si se'n fa el test de Ljung-Box dels errors; si
# s'interpreta a la Part II; si és un banc de comparació; si divideix l'rMAE,
# `"main"`, o un rMAE secundari, `"secondary"`; si se'n compta la selecció d'Uniejewski
# et al. (2016); i, de la que en té, la columna del comptador de dies.
_COPIED = (
    "ljung_box_tested",
    "interpreted",
    "benchmark",
    "denominator",
    "selection",
    "counter",
)

# El final d'una línia tallada.
_MORE = "..."

# Cada procés que fa una unitat d'una família, a la seva línia.
_WORKER = "·"

# Les unitats d'una seed, en l'ordre de les seves columnes: els trials de la seva cerca
# i els seus ajustos.
_KINDS = ("trial", "fit")

# Els fitxers d'una cerca, per seed: el study d'Optuna i el registre del que ha triat.
_STUDY = "seed_{seed}.db"
_RECORD = "seed_{seed}.json"

# El fitxer on cada procés d'una passada escriu la seva sortida, i on van les traces de
# les seves fallades i el que en diu el pare: cada trial que divergeix, cada ajust que
# s'atura i cada cerca acabada.
_WORKERS_LOG = "workers.log"


def _trainer(family):
    """Return the plan of a family and the `train` of its model.

    The plan is its entry of `FAMILIES`, as a run plans it. Each model loads when its
    family is asked for, so that a run loads only the models it uses.
    """
    if family == "dnn":
        from epf.run.dnn_plan import FAMILIES
        from epf.run.dnn_train import train
    elif family == "elastic_net":
        from epf.run.elastic_net_plan import FAMILIES
        from epf.run.elastic_net_train import train
    elif family == "lightgbm":
        from epf.run.lightgbm_plan import FAMILIES

        return FAMILIES[family], _train_tree
    elif family == "date_probe":
        from epf.run.date_probe import FAMILIES, train
    elif family == "floor":
        from epf.run.floor_train import FAMILIES, train
    elif family in families.MODELS["naive"]:
        from epf.run.naive_train import FAMILIES, train
    else:
        raise KeyError(family)
    return FAMILIES[family], train


def _train_tree(family, folder, seed, configuration, explained_days, built):
    """Ajusta, comprova, puntua i desa una configuració de l'arbre del pla d'una seed.

    `explained_days` són els dies de prova que s'expliquen, tots amb `None`, i `built`
    les matrius de la passada. Torna com s'ha aturat l'ajust, com `said`.
    """
    import numpy as np

    from epf.run.shared import partition
    from epf.run.shared.record import save_model
    from epf.shared.groups.column_group import group
    from epf.run.attribution import fitted
    from epf.run.stop import said
    from epf.run.shared.priced import priced

    X, y = built.hourly
    groups = np.array([group(column, built.information) for column in X.columns])
    parts = partition.partition(built, seed)
    explained = parts.test if explained_days is None else parts.test[:explained_days]
    rank = configuration["rank"]
    found = fitted(
        X,
        y,
        groups,
        parts,
        explained,
        seed,
        configuration["numbers"],
        with_interactions=rank == 0,
    )
    found = priced(found, built, parts.test)
    path = folder / family_files.MODEL.format(seed=seed, rank=rank)
    save_model(path, parts, explained, found, rank)
    return said(int(found.arrays["trees"]))


def _plans(chosen, values):
    """Torna com es planifica cada família triada, i les famílies que es cerquen.

    De cada família, la seva entrada de `FAMILIES` i quantes configuracions en guarda
    de cada seed, amb `values`, els valors de `parameters.chosen`. Les que es cerquen
    són les cerques que llegeix cada família que en guarda alguna, en l'ordre de les
    cerques: la sonda de datació fa cercar l'arbre.
    """
    plans = {family: _trainer(family)[0] for family in chosen}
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


def _otherwise(where, smoke, fingerprints):
    """Torna com es va començar una passada que no es pot continuar, o `None`.

    No es pot continuar si la van començar unes altres matrius o unes altres
    biblioteques, perquè les seves famílies no es podrien comparar, ni una d'assaig
    començada amb una altra variant que la d'ara, `smoke`, que hi barrejaria els valors
    de dues. Un altre codi no ho impedeix: si el canvi és de mètode, i no un comentari,
    una figura o un flux ja fet, ho ha de saber qui la continua.
    """
    differ, begun = set(), set()
    for path in sorted(where.glob(f"*/{family_files.FAMILY_RECORD}")):
        made = json.read(path)
        differ |= {
            name
            for name in pass_fingerprints.DIFFERENT
            if name != "code" and made.get(name) != fingerprints[name]
        }
        begun.add(made.get("smoke"))
    if differ:
        then = [
            pass_fingerprints.DIFFERENT[name]
            for name in pass_fingerprints.DIFFERENT
            if name in differ
        ]
        return f"es va començar amb {' i '.join(then)}"
    variants = sorted(map(str, begun - {smoke}))
    if variants:
        return f'es va començar amb "{parameters.flag(variants[0])}"'
    return None


def _other_code(where, fingerprints):
    """Diu si alguna família d'una passada es va començar amb un altre codi."""
    return any(
        json.read(path).get("code") != fingerprints["code"]
        for path in where.glob(f"*/{family_files.FAMILY_RECORD}")
    )


def _counted(count, one, many):
    """Torna `1 trial` o `3 trials`, de `one` i `many`, el singular i el plural."""
    return f"{count} {one if count == 1 else many}"


def _progress(where, values, readable):
    """Torna fins on ha arribat cada família d'una passada, com el bloc de la passada.

    De cada família de `readable`, les que les matrius de la passada deixen ajustar, les
    seeds acabades i els ajustos que té de tots els del seu pla, amb `values`, els
    valors de `parameters.chosen` amb què es va començar: una seed sense pla en té
    tants com en guardarà, i una família que encara no té registre, tots per fer.
    """
    plans, kept, _ = _plans(families.EVERY, values)
    columns = {}
    for family in readable:
        recorded = completion.recorded(where / family) or {}
        absent = completion.missing(where / family) if recorded else {}
        # Una família que no es cerca n'ajusta una sola, sense números.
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


def _on_disk(smoke, values, searched, matrices, fingerprints):
    """Torna el que una passada nova substituiria: de cada cosa, els camins i una línia.

    És tot el que hi ha a la carpeta de les passades del tipus, i cada study que la
    passada obriria, de les famílies de `searched` a les seeds de `values`, els valors
    de `parameters.chosen`, que es va fer d'una altra manera, amb el seu registre. Una
    passada que es podria continuar diu fins on ha arribat cada família, i si es va
    començar amb un altre codi, i una que no, per què. Llegeix els studies que hi són i
    no en crea cap. `matrices` i `fingerprints` són les de la passada, i les passades i
    els studies, els del seu information set.
    """
    found = []
    set_name = matrices.information.name
    readable, _ = _readable(families.EVERY, matrices)
    named = pass_names.named_runs(smoke, set_name)
    runs = paths.runs(smoke, set_name)
    for path in sorted(runs.iterdir()) if runs.exists() else []:
        shown = paths.relative(path) + ("/" if path.is_dir() else "")
        if path not in named:
            count = ""
            if path.is_dir():
                files = sum(one.is_file() for one in path.rglob("*"))
                count = _counted(files, "fitxer", "fitxers") + ", "
            found.append(([path], f"{shown}: {count}no és cap passada"))
            continue
        otherwise = _otherwise(path, smoke, fingerprints)
        if otherwise is not None:
            found.append(([path], f"La passada {path.name} {otherwise}"))
            continue
        if _other_code(path, fingerprints):
            shown += ", començada amb un altre codi"
        found.append(([path], "\n".join([shown, *_progress(path, values, readable)])))
    for family in searched:
        searcher = _searcher_of(family)
        X, _ = getattr(matrices, searcher.matrix)
        folder = _folder(smoke, set_name, family)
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
                    f"{paths.relative(store)}: "
                    f"{_counted(study.count(), 'trial', 'trials')}, "
                    f"es va fer {why}",
                )
            )
    return found


def _replaced(found, smoke, set_name):
    """Esborra cada camí de `found`, un cop vist que tots són del tipus i del set.

    El tipus és `smoke`, i el set, l'information set `set_name`. Abans d'esborrar-ne
    cap, falla si algun no hi és o no és a la carpeta de les passades o de les cerques
    del tipus i del set: no esborra mai res de fora.
    """
    import shutil

    roots = (paths.runs(smoke, set_name), paths.searches(smoke, set_name))
    every = [path for held, _ in found for path in held]
    for path in every:
        if not path.exists() or not any(path.is_relative_to(root) for root in roots):
            raise ValueError(
                f"{paths.relative(path)} ja no hi és, o no és a la carpeta de les "
                "passades ni de les cerques del tipus"
            )
    for path in every:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()


def _where(smoke, values, chosen, searched, matrices, fingerprints, answer):
    """Torna on es fa la passada: una de nova d'avui, o la del tipus continuada.

    Les passades i els studies són els de l'information set de `matrices`. Sense res a
    la carpeta de les passades del tipus ni cap study fet d'una altra manera, és una
    de nova. Si no, en mostra cada cosa i pregunta si se substitueix: amb `y`, ho
    esborra i en fa una de nova; amb `n`, si la passada més nova de la forma del
    tipus es pot continuar i alguna família de `chosen`, les triades, no hi és
    completa, pregunta si es continua, dient-ne l'altre codi si es va començar amb
    un altre. Qualsevol altre `n` atura la comanda. `answer`, `replace` o
    `continue`, respon les preguntes sense terminal com les opcions del seu nom, i
    `None` les fa. Refusa sense terminal o sense resposta, i llavors no esborra res.
    """
    from epf import Declined

    set_name = matrices.information.name
    found = _on_disk(smoke, values, searched, matrices, fingerprints)
    if not found:
        return pass_names.next_run(smoke, set_name, datetime.datetime.now())
    sys.tell("\n\n".join(line for _, line in found) + "\n")
    flag = f"--{answer}" if answer else None
    if flag is None and not sys.interactive():
        raise Refusal(
            "sense terminal, no es pot preguntar si se substitueix el que hi ha en disc"
        )
    replaced = _answered(
        "Substituir el que hi ha en disc? [y/n] ", flag, answer == "replace"
    )
    if replaced:
        _replaced(found, smoke, set_name)
        return pass_names.next_run(smoke, set_name, datetime.datetime.now())
    latest = _continuable(smoke, set_name, chosen, fingerprints)
    if latest is None:
        raise Declined
    other = " amb un altre codi" if _other_code(latest, fingerprints) else ""
    if not _answered(
        f"Continuar la passada {latest.name}{other}? [y/n] ", flag, answer == "continue"
    ):
        raise Declined
    return latest


def _answered(question, flag, given):
    """Torna la resposta a una pregunta de sí o no, i deixa una línia en blanc.

    Amb l'opció `flag`, la resposta és `given`, que s'escriu darrere de la pregunta en
    lloc de preguntar-la; sense, `None`, es pregunta. Refusa que l'entrada s'acabi
    sense cap resposta.
    """
    if flag is not None:
        sys.tell(f"{question}{'y' if given else 'n'} ({flag})")
        answer = given
    else:
        answer = _yes_or_no(question)
        if answer is None:
            raise Refusal("sense resposta, es conserva el que hi ha en disc")
    sys.tell()
    return answer


def _continuable(smoke, set_name, chosen, fingerprints):
    """Torna l'última passada del tipus i de l'information set si es pot continuar.

    Si no, `None`. No es pot continuar si no n'hi ha cap, si totes les famílies de
    `chosen`, les triades, hi són completes, o si es va començar d'una altra manera, com
    diu `_otherwise`.
    """
    named = pass_names.named_runs(smoke, set_name)
    if not named:
        return None
    latest = named[-1]
    if all(completion.complete(latest / family) for family in chosen):
        return None
    if _otherwise(latest, smoke, fingerprints):
        return None
    return latest


def _readable(chosen, matrices):
    """Torna les famílies de `chosen` que es poden ajustar amb unes matrius.

    Una família que declara les columnes que llegeix, `reads`, no s'ajusta si a la
    matriu per hora de `matrices` li'n falta alguna. Torna també una línia per cada una
    que no, que ho diu.
    """
    columns = set(matrices.hourly[0].columns)
    kept, said = [], []
    for family in chosen:
        plan = _trainer(family)[0]
        missing = [one for one in plan.get("reads", ()) if one not in columns]
        if missing:
            said.append(f"{family}: no s'ajusta, sense {', '.join(missing)}")
        else:
            kept.append(family)
    return kept, said


def _said(deleted):
    """Torna les línies que diuen els dies suprimits del període, `deleted`.

    Primer quants són, i quantes setmanes de quantes; després, una línia per tram de
    dies seguits amb el mateix motiu.
    """
    from epf.run.deletion_reasons import NO_WHOLE_WEEK, WEEK
    from epf.shared.calendar.days_per_week import DAYS_PER_WEEK
    from epf.parameters import DEVELOPMENT

    days = (DEVELOPMENT[1] - DEVELOPMENT[0]).days + 1
    weeks = sum(why != NO_WHOLE_WEEK for why in deleted.values()) // DAYS_PER_WEEK
    lines = [
        f"{_counted(len(deleted), 'dia suprimit', 'dies suprimits')} del període, "
        f"{_counted(weeks, 'setmana', 'setmanes')} de {days // DAYS_PER_WEEK}"
    ]
    stretches = []
    for day, why in deleted.items():
        if stretches and stretches[-1][2] == why and (day - stretches[-1][1]).days == 1:
            stretches[-1][1] = day
        else:
            stretches.append([day, day, why])
    for first, last, why in stretches:
        shown = f"{first}" if first == last else f"de {first} a {last}"
        if why == WEEK:
            said = "la seva setmana"
        elif why == NO_WHOLE_WEEK:
            said = "cap setmana sencera"
        else:
            said = f"sense {', '.join(why)}"
        lines.append(f"{shown}: {said}")
    return lines


def _train(family, folder, seed, configuration, explained_days, fingerprints, set_name):
    """Ajusta una configuració d'una família en una seed, una tasca de `pool`.

    Crida el `train` del model de la família amb les matrius de l'information set
    `set_name`. Torna quants segons ha trigat, sense importar-lo, com s'ha aturat
    l'ajust, el que torna `train`, `None` d'un que no s'atura, i quan ha començat, en
    hora local amb la seva diferència d'UTC. Refusa un codi,
    unes matrius o unes biblioteques que no són els de `fingerprints`, les empremtes amb
    què es va començar o continuar la passada.
    """
    import time

    built = task_matrices.built_for(set_name, fingerprints)
    train = _trainer(family)[1]
    # Amb la diferència d'UTC, perquè l'hora local sola es repeteix quan s'endarrereix
    # el rellotge a l'octubre.
    started = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    # Cada tasca té un procés nou, que l'importa abans: els segons són els de l'ajust
    # sol.
    clock = time.time()
    said = train(family, folder, seed, configuration, explained_days, built)
    return time.time() - clock, said, started


def _ordered(by_seed):
    """Torna un diccionari de seeds, escrites com a text, en ordre de seed."""
    return dict(sorted(by_seed.items(), key=lambda item: int(item[0])))


def _planned(folder, seed, configurations):
    """Desa al registre d'una família el pla d'una seed, que ja no canvia."""
    path = folder / family_files.FAMILY_RECORD
    found = json.read(path)
    found["configurations"][str(seed)] = configurations
    found["configurations"] = _ordered(found["configurations"])
    json.write(path, found)


def _timed(folder, seed, rank, seconds, code, started, load):
    """Desa al registre d'una família el temps, el codi i la càrrega d'un ajust.

    Els segons, el codi, `code`, quan ha començat, `started`, i la càrrega de la
    màquina quan ha tornat, `load`, cada un al costat dels dels altres ajustos, per
    seed i lloc.
    """
    path = folder / family_files.FAMILY_RECORD
    found = json.read(path)
    # El registre d'una passada començada abans que es desessin.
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
    """Una passada: els plans de les famílies triades, la seva cerca i la cua d'ajustos.

    Dona al pool les tasques família per família, i el pla d'una seed d'una família que
    es cerca quan la seva cerca té tots els trials.
    """

    def __init__(self, where, smoke, values, chosen, fingerprints, matrices):
        """Obre la cerca, escriu la passada a `where` i fa cada pla que ja pot.

        `smoke` és la variant d'assaig, `values` els valors de `parameters.chosen`,
        `chosen` les famílies triades, i `fingerprints` i `matrices` les de la passada.
        La cerca refusa abans que s'escrigui res de la passada. Escriu el registre de
        cada família que encara no en té, i el bloc es mostra des d'aquí.
        """
        from epf.shared.information_sets import information

        self.where, self.values, self.chosen = where, values, chosen
        self.fingerprints = fingerprints
        self.set_name = matrices.information.name
        continued = where.exists()
        self.plans, self.kept, self.searched = _plans(chosen, values)
        self.searching = _Search(
            smoke,
            self.searched,
            values["SEEDS"],
            values["TRIALS"],
            matrices,
            fingerprints,
            where / _WORKERS_LOG,
        )
        where.mkdir(parents=True, exist_ok=True)
        day_files.write(matrices, where)
        # Els trials són els de la cerca, que porta cada configuració.
        written = {name: value for name, value in values.items() if name != "TRIALS"}
        for family in chosen:
            if completion.recorded(where / family) is None:
                json.write(
                    where / family / family_files.FAMILY_RECORD,
                    {
                        "family": family,
                        "smoke": smoke,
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
            f"{'Continuant passada' if continued else 'Passada'} {where.name}",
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
        # Cada ajust planificat que falta, en l'ordre de les famílies, de les seeds i
        # dels llocs; la d'una seed acabada de cercar s'hi afegeix al final.
        self.queue = [
            (family, seed, configuration)
            for family in chosen
            for seed, absent in missing[family].items()
            for configuration in absent
        ]

    def planned(self, family, seed):
        """Fa, desa i torna el pla d'una seed d'una família, o `None` si no pot.

        No pot mentre la cerca de la seed que la família llegeix no és acabada, ni si en
        acabar no té cap trial que puntuï. D'una família que es cerca, abans copia el
        study de la seed a la passada, a la carpeta de la família que el va fer, si
        encara no hi és.
        """
        from epf.run import study_copy

        made = None
        if self.kept[family]:
            searched_as = self.plans[family]["searched_as"]
            made = self.searching.found(searched_as, seed)
            if made is None or not made["ranked"]:
                return None
            # Abans del pla: una passada continuada no torna a fer el d'una seed, i
            # una aturada entre tots dos la deixaria sense còpia.
            study_copy.copied(
                self.searching.store(searched_as, seed),
                self.where / searched_as / _STUDY.format(seed=seed),
            )
        configured = _configurations(made, self.kept[family])
        _planned(self.where / family, seed, configured)
        return configured

    def _units(self, family, seed, recorded, missing):
        """Torna les unitats de cada tipus d'una seed d'una família, i les que ja té.

        `recorded` i `missing` són el pla de cada família i els seus ajustos que falten,
        com diu `completion.missing`.
        """
        found = {}
        if family in self.searched:
            found["trial"] = self.searching.counts(family, seed)
        if family in self.chosen:
            configured = recorded[family].get(seed)
            if configured is None:
                # Abans del pla, les que en guardarà com a molt; una família que llegeix
                # una cerca que no es fa no en sap els trials.
                trials = self.searching.trials.get(
                    self.plans[family]["searched_as"], self.kept[family]
                )
                found["fit"] = (min(self.kept[family], trials), 0)
            else:
                absent = missing[family].get(seed, [])
                found["fit"] = (len(configured), len(configured) - len(absent))
        return found

    def tasks(self):
        """Dona les tasques de la passada, un generador que el pool llegeix.

        Cada una és la primera a punt de la primera família, en l'ordre de les
        famílies, que en té alguna: de les seves seeds en ordre, els trials d'una seed i
        després els seus ajustos. Una família que només en té de pendents se salta, i
        `None` vol dir que cap no en té cap a punt mentre els trials que falten esperen
        els que encara no han tornat.
        """
        while True:
            task = self._next()
            if task is None and not self.searching.in_flight():
                return
            yield task

    def _next(self):
        """Torna la tasca següent de `tasks`, o `None` si cap no és a punt."""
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
                            _train,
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
        """Desa el que torna una tasca, un ajust o un trial.

        D'un ajust, els segons, el codi que l'ha fet, quan ha començat i la càrrega de
        la màquina quan torna, i com s'ha aturat, al fitxer dels processos. Quan amb el
        trial la cerca de la seed ja és acabada, planifica cada família triada que la
        llegeix, i en posa els ajustos a la cua.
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
        """Dona per fallat a la cerca un trial que no ha tornat cap resultat."""
        if label[2] == "trial":
            self.searching.failed(label)

    def undone(self):
        """Torna les famílies triades que no són completes, en ordre."""
        return [
            family
            for family in self.chosen
            if not completion.complete(self.where / family)
        ]


def main(arguments):
    """Fa una passada, la comanda `epf run`.

    Abans d'escriure res, pregunta si se substitueix o es continua el que hi ha en disc,
    com diu `_where`, també una passada començada amb un altre codi, i diu els dies
    suprimits del període i les famílies triades que les matrius de l'information set no
    deixen ajustar, que en surten. Cerca el que falta i, amb els mateixos processos,
    ajusta cada configuració planificada que falta, com diu `completion.missing`, i en
    desa al registre de la família el codi que l'ha fet. Una seed d'una família que no
    es cerca rep el pla de seguida, i una d'una que es cerca, les millors configuracions
    de la seva cerca quan la té acabada; el pla queda al registre de la família i ja no
    canvia. Dibuixa les figures si cap seed no ha fallat, i si no, n'escriu les
    mètriques principals de la Part I. Refusa abans d'escriure la passada el que no pot
    fer; un study refusat deixa a la carpeta de les cerques els que s'han obert abans,
    nous i sense cap trial, que la passada següent reinicia en obrir-los. Acaba amb un
    refús si alguna seed ha fallat, i amb un `RuntimeError` si, sense cap fallada, a
    alguna família li falta el pla d'una seed o un ajust.
    """
    from epf.shared import figures, tables
    from epf.shared.information_sets import resolved_set
    from epf.run import matrix, pool
    from epf.parameters import THREADS, WORKERS

    values = parameters.chosen(arguments.smoke, _READ)
    information_set = resolved_set.resolved(arguments.set_name)
    matrices = matrix.matrices(day_files.series(), information_set)
    chosen, skipped = _readable(_named(arguments.family), matrices)
    if not chosen:
        raise Refusal(
            f"cap família triada no es pot ajustar amb {information_set.name}"
        )
    fingerprints = pass_fingerprints.fingerprints(matrices)
    searched = _plans(chosen, values)[2]
    where = _where(
        arguments.smoke,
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
    run = _Run(where, arguments.smoke, values, chosen, fingerprints, matrices)
    pool.done(
        run.tasks(),
        WORKERS,
        THREADS,
        where / _WORKERS_LOG,
        run.block,
        run.returned,
        run.failed,
    )
    if run.block.failed:
        tables.write(where, main_only=True)
        counted = _counted_failed(run.block.failed, families.EVERY)
        log = paths.relative(where / _WORKERS_LOG)
        raise Refusal(f"la passada {where.name} no és acabada: {counted}; llegir {log}")
    undone = run.undone()
    if undone:
        tables.write(where, main_only=True)
        # Sense cap seed fallada, només un error del codi hi deixa res per fer, i en
        # mostra el traceback.
        raise RuntimeError(
            f"la passada {where.name} no és acabada i cap seed no ha fallat: "
            + (
                f"1 família no és completa, {undone[0]}"
                if len(undone) == 1
                else f"{len(undone)} famílies no són completes, la primera {undone[0]}"
            )
        )
    figures.draw(where)


def _named(names):
    """Torna les famílies que diu `names`, en ordre.

    Totes si `names` és `None`, i cap si cap no hi és. Un model diu totes les seves
    famílies, i on un model i una família es diuen igual, el nom és el del model:
    `lightgbm` vol dir l'arbre i la seva sonda de datació. Refusa un nom que no és cap
    família ni cap model.
    """
    from epf.shared.families import EVERY, MODELS

    if names is None:
        return list(EVERY)
    unknown = [name for name in names if name not in MODELS and name not in EVERY]
    if unknown:
        quoted = ", ".join(f'"{name}"' for name in unknown)
        verb = "és" if len(unknown) == 1 else "són"
        raise Refusal(
            f"{quoted} no {verb} cap família ni cap model; les famílies: "
            f"{', '.join(EVERY)}; els models: {', '.join(MODELS)}"
        )
    wanted = {family for name in names for family in MODELS.get(name, (name,))}
    return [family for family in EVERY if family in wanted]


def _cut(line, columns):
    """Torna la primera fila de `line` tallada a `columns` columnes.

    Si en treu res, acaba amb `_MORE`. Amb 0 columnes, que és com respon un terminal que
    no diu la seva amplada, no la talla pel llarg.
    """
    first, newline, _ = line.partition("\n")
    # Una columna de marge: hi ha terminals que parteixen la línia que hi arriba.
    room = columns - 1 if columns else len(first) + len(_MORE)
    if len(first) <= room and not newline:
        return first
    return first[: max(room - len(_MORE), 0)] + _MORE


def _word(word, total):
    """Torna `word` en singular per a una sola unitat, i en plural per a la resta."""
    return word if total == 1 else f"{word}s"


def _tally(done, total, word, digits=0):
    """Torna `3/10 seeds`, amb les xifres de cada nombre a `digits`."""
    return f"{done:>{digits}}/{total:<{digits}} {_word(word, total)}"


def _counted_failed(failed, order):
    """Torna `2 seeds han fallat, la primera lightgbm seed 3`.

    `failed` són les seeds fallades, `(família, seed)`, i la primera és en l'ordre de
    les famílies, `order`.
    """
    family, seed = min(failed, key=lambda one: (order.index(one[0]), one[1]))
    first = f"{family} seed {seed}"
    if len(failed) == 1:
        return f"1 seed ha fallat, {first}"
    return f"{len(failed)} seeds han fallat, la primera {first}"


def _aligned(columns):
    """Torna la línia de recomptes de cada família, alineada amb les altres, pel nom.

    `columns` dona de cada família, en ordre, el recompte de les seves seeds i el de
    cada tipus de `_KINDS`, `(acabades, total, paraula)`, o `None` el d'un tipus que no
    fa: `floor  2/2 seeds    2/2 fits`.
    """
    width = max(len(family) for family in columns)
    # Cada columna que alguna família té, amb les xifres del seu total més llarg i les
    # lletres de la seva paraula més llarga, que l'alineen.
    shown = []
    for number in range(1 + len(_KINDS)):
        present = [found[number] for found in columns.values() if found[number]]
        if present:
            digits = max(len(str(total)) for _, total, _ in present)
            letters = max(len(_word(word, total)) for _, total, word in present)
            shown.append((number, digits, letters))
    counts = {}
    for family, found in columns.items():
        parts = []
        for number, digits, letters in shown:
            text = _tally(*found[number], digits) if found[number] else ""
            parts.append(f"{text:<{2 * digits + 2 + letters}}")
        counts[family] = f"{family:<{width}}  {'    '.join(parts)}".rstrip()
    return counts


class _Block:
    """El bloc d'una passada, que escriu a stderr.

    `title` va a la primera línia, i a sota, cada seed que falla, sencera; el bloc que
    es torna a escriure són les línies de les famílies. `planned` són les seeds de cada
    família, cada una amb una parella `(unitats, acabades)` per tipus de `_KINDS`, sense
    el que la família no fa: els trials d'una família que es cerca, els ajustos d'una
    que s'ajusta. `failed` són les seeds fallades, `(família, seed)`, en l'ordre en què
    han fallat.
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
        if self.live:
            self._draw()

    def start(self, family):
        """Compta un procés que comença una unitat d'una família."""
        self.working[family] += 1
        if self.live:
            self._draw()

    def advance(self, family, seed, kind):
        """Compta una unitat acabada d'una seed, i la seed quan és la seva última.

        `kind` és el tipus de la unitat, de `_KINDS`. Fora d'un terminal, només es veu
        la seed acabada.
        """
        self.working[family] -= 1
        self.done[family][seed][kind] += 1
        if self.live:
            self._draw()
        elif kind == self._last(family, seed) and self._finished(family, seed):
            sys.write(f"{family}: {self._count(family)}\n")

    def plan(self, family, seed, units):
        """Posa els ajustos d'una seed quan se'n fa el pla, `units`."""
        self.units[family][seed]["fit"] = units
        if self.live:
            self._draw()

    def fail(self, family, seed, message):
        """Compta una unitat fallada i, la primera vegada, la seed i el seu missatge.

        Les unitats de la seed que ja es feien poden fallar també.
        """
        self.working[family] -= 1
        self.stop(family, seed, message)

    def stop(self, family, seed, message):
        """Compta una seed fallada, la primera vegada, amb el seu missatge."""
        if not self.stopped(family, seed):
            self.failed.append((family, seed))
            line = f"error: {family} seed {seed} ha fallat: {message}"
            if self.live:
                # A sobre de les famílies, i ja no es torna a escriure: hi pot ocupar
                # tantes files com li calguin.
                sys.write(self._erased() + line + "\n")
                self.shown = 0
            else:
                sys.write(line + "\n")
        if self.live:
            self._draw()

    def stopped(self, family, seed):
        """Diu si una seed ha fallat, i ja no se n'ha de fer cap altra unitat."""
        return (family, seed) in self.failed

    def close(self):
        """Deixa l'estat final, amb les línies senceres en un terminal.

        Cap procés no hi fa res: o han acabat, o un Ctrl+C els ha aturat.
        """
        self.working = dict.fromkeys(self.working, 0)
        if self.live:
            self._draw(whole=True)

    def _last(self, family, seed):
        """Torna el tipus de la unitat amb què acaba una seed.

        Són els ajustos, i els trials d'una família que es cerca només per a una altra.
        """
        return "fit" if "fit" in self.units[family][seed] else "trial"

    def _finished(self, family, seed):
        last = self._last(family, seed)
        return self.done[family][seed][last] >= self.units[family][seed][last]

    def _columns(self, family):
        """Torna el recompte de les seeds d'una família i el de cada tipus de `_KINDS`.

        Cada un és `(acabades, total, paraula)`, i el d'un tipus que la família no fa,
        `None`.
        """
        seeds = self.units[family]
        found = [
            (sum(self._finished(family, seed) for seed in seeds), len(seeds), "seed")
        ]
        for kind in _KINDS:
            if any(kind in units for units in seeds.values()):
                done = sum(self.done[family][seed][kind] for seed in seeds)
                total = sum(units[kind] for units in seeds.values())
                found.append((done, total, kind))
            else:
                found.append(None)
        return found

    def _count(self, family):
        """Torna `3/10 seeds    212/500 trials    3/10 fits` d'una família."""
        return "    ".join(
            _tally(*column) for column in self._columns(family) if column
        )

    def _lines(self):
        counts = _aligned({family: self._columns(family) for family in self.units})
        # Les línies no fan la mateixa amplada.
        longest = max(len(count) for count in counts.values())
        # Separades de les fallades de sobre.
        lines = [""] if self.failed else []
        for family, line in counts.items():
            if self.working[family]:
                line = f"{line:<{longest}}    {_WORKER * self.working[family]}"
            count = sum(failed == family for failed, _ in self.failed)
            if count:
                line += f", {count} {'ha' if count == 1 else 'han'} fallat"
            lines.append(line)
        return lines

    def _draw(self, whole=False):
        """Torna a escriure el bloc al seu lloc, cada línia tallada a una fila.

        Amb `whole`, quan ja no s'ha de tornar a escriure, les línies van senceres.
        """
        lines = self._lines()
        if not whole:
            # Una línia que es partís en dues files faria pujar el cursor massa poc, i
            # un bloc més alt que la pantalla no es pot tornar a escriure.
            columns = sys.stderr_measured(os.terminal_columns)
            lines = [_cut(line, columns) for line in lines]
        sys.write(self._erased() + "\n".join(lines) + "\n")
        self.shown = len(lines)

    def _erased(self):
        """Torna el que puja el cursor a l'inici del bloc escrit i l'esborra."""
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
    """Ajusta els valors d'un trial d'una família en una seed, una tasca de `pool`.

    Torna els números, la puntuació i on s'ha aturat l'ajust. Refusa un codi, unes
    matrius o unes biblioteques que no són els de `fingerprints`, les empremtes amb què
    es va començar o continuar la passada, les matrius les de l'information set
    `set_name`.
    """
    from epf.run.shared import partition

    built = task_matrices.built_for(set_name, fingerprints)
    searcher = _searcher_of(family)
    X, y = getattr(built, searcher.matrix)
    parts = partition.partition(built, seed)
    return _tried(searcher, family, drawn, X, y, parts, seed)


class _Search:
    """La cerca d'una passada: el study de cada família que es cerca, a cada seed.

    Porta els trials demanats que encara no han tornat i el registre de cada seed que ja
    té tots els seus trials.
    """

    def __init__(self, smoke, searched, seeds, trials, built, fingerprints, log):
        """Obre el study de cada família de `searched` a cada seed de `seeds`.

        Els trials de cada seed són els de la família, i com a molt `trials`, si no és
        `None`. `built` i `fingerprints` són les matrius i les empremtes de la passada,
        i `log`, el fitxer dels seus processos, on va cada trial que divergeix i cada
        cerca acabada. Els studies són els de l'information set de les matrius. Refusa
        un study fet d'una altra manera abans de desar cap registre, i desa el de cada
        seed que ja té tots els seus trials.
        """
        # Al pare, cada study que crea seria una línia d'Optuna a sobre del bloc.
        optuna.quiet()
        self.smoke, self.fingerprints = smoke, fingerprints
        self.set_name = built.information.name
        self.log = log
        self.trials, self.studies = {}, {}
        for family in searched:
            searcher = _searcher_of(family)
            self.trials[family] = _trials(searcher, trials)
            X, _ = getattr(built, searcher.matrix)
            _folder(smoke, self.set_name, family).mkdir(parents=True, exist_ok=True)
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
        # Els trials que té cada seed, i el trial demanat per cada tasca que encara no
        # ha tornat. Un trial que divergeix hi compta, com a la cerca de Marcjasz et al.
        # (2023), on l'`optimize` d'Optuna el compta entre els seus, i no se'n demana
        # cap altre en lloc seu.
        self.done = {
            key: len(study.completed()) + len(study.diverged())
            for key, study in self.studies.items()
        }
        self.pending = {}
        # Els trials d'una onada demanats a Optuna que encara no s'han donat. No compten
        # com a pendents: els d'una seed fallada no es donen mai, i la passada no
        # s'acabaria.
        self.queued = {key: [] for key in self.studies}
        self.records = {}
        for family, seed in self.studies:
            if self.done[family, seed] >= self.trials[family]:
                self._saved(family, seed)

    def ask(self, family, seed):
        """Torna la tasca del trial següent d'una família en una seed, o `None`.

        Una família que es cerca en onades, amb `TRIALS_PER_WAVE`, en demana cada una
        sencera quan l'anterior ha tornat sencera, i en dona els trials d'un en un.
        `None` si la seed ja té demanats tots els seus trials, o si la seva onada encara
        en té de pendents.
        """
        searcher, queued = _searcher_of(family), self.queued[family, seed]
        if not queued:
            out = sum(label[:2] == (family, seed) for label in self.pending)
            left = self.trials[family] - self.done[family, seed] - out
            wave = searcher.per_wave
            if left <= 0 or (out and wave > 1):
                return None
            study = self.studies[family, seed]
            queued += [_asked(study, searcher, family) for _ in range(min(wave, left))]
        trial, drawn = queued.pop(0)
        label = (family, seed, "trial", trial.number)
        self.pending[label] = trial
        return label, _trial, (family, seed, drawn, self.fingerprints, self.set_name)

    def store(self, family, seed):
        """Torna el fitxer del study d'una família en una seed."""
        folder = _folder(self.smoke, self.set_name, family)
        return folder / _STUDY.format(seed=seed)

    def in_flight(self):
        """Diu si algun trial demanat encara no ha tornat."""
        return bool(self.pending)

    def returned(self, label, result):
        """Desa al seu study el que torna un trial.

        `result` és el que torna, els números, la puntuació i on s'ha aturat l'ajust.
        Torna el registre de la seed si amb aquest trial ja els té tots, i ho diu al
        fitxer dels processos, i si no, `None`.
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
            self._logged(f"{family} seed {seed} trial {number} ha divergit: {score}")
        self.done[family, seed] += 1
        if self.done[family, seed] < self.trials[family]:
            return None
        trials = self.trials[family]
        self._logged(
            f"{family} seed {seed}: cerca acabada amb "
            + ("el seu trial" if trials == 1 else f"els seus {trials} trials")
        )
        return self._saved(family, seed)

    def failed(self, label):
        """Dona per fallat al seu study un trial que no ha tornat cap resultat."""
        _abandoned(self.pending.pop(label))

    def found(self, family, seed):
        """Torna el registre d'una seed que ja té tots els seus trials, o `None`."""
        return self.records.get((family, seed))

    def unscored(self, family, seed):
        """Torna per què una seed amb tots els seus trials no en té cap que puntuï.

        Torna `None` si en té algun, o si encara no els té tots.
        """
        found = self.records.get((family, seed))
        if found is None or found["ranked"]:
            return None
        count = len(self.studies[family, seed].diverged())
        if count == 1:
            return "el seu trial ha divergit"
        return f"els seus {count} trials han divergit"

    def counts(self, family, seed):
        """Torna els trials d'una seed i els que ja té, `(trials, fets)`."""
        return self.trials[family], min(self.done[family, seed], self.trials[family])

    def _logged(self, line):
        """Afegeix una línia al fitxer dels processos de la passada."""
        with open(self.log, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def _saved(self, family, seed):
        """Desa el registre d'una seed que ja té tots els seus trials, i el torna."""
        found = searches.record(self.studies[family, seed], family, seed, self.smoke)
        _save(found, self.smoke, self.set_name)
        self.records[family, seed] = found
        return found


def _folder(smoke, set_name, family):
    """Torna la carpeta de la cerca d'una família en un information set.

    La d'assaig si `smoke`.
    """
    return paths.searches(smoke, set_name) / family


def _trials(searcher, cap):
    """Torna els trials de la cerca d'un cercador a cada seed.

    Són tots els punts de la seva graella, `grid`, o, sense, els seus `trials`; i com
    a molt `cap`, si no és `None`.
    """
    import math

    if searcher.grid is None:
        own = searcher.trials
    else:
        own = math.prod(len(values) for values in searcher.grid.values())
    return own if cap is None else min(own, cap)


def _stored(store, family, seed):
    """Torna el study d'una família en una seed que hi ha a `store`, o `None`.

    No el crea mai: sense el fitxer, torna `None`.
    """
    if not store.exists():
        return None
    return optuna.loaded(store, family, seed)


def _asked(study, searcher, family):
    """Demana un trial al study i el torna amb els valors que el cercador en treu."""
    trial = study.ask()
    return trial, searcher.drawn(family, trial)


def _tried(searcher, family, drawn, X, y, parts, seed):
    """Ajusta els valors d'un trial, `drawn`, i en torna els números i la puntuació.

    S'ajusta amb les files d'entrenament de `parts` i es puntua sobre les de validació,
    i la matriu no n'hi dona cap altra. Els números són els valors en la forma en què
    els pren l'ajust. Torna també on s'ha aturat l'ajust, el que en desa el cercador.
    """
    train, validate = X.index.isin(parts.training), X.index.isin(parts.validation)
    return searcher.trial(
        family, drawn, (X[train], y[train]), (X[validate], y[validate]), seed
    )


def _abandoned(trial):
    """Dona per fallat al seu study un trial que no ha tornat cap resultat."""
    trial.fail()


def _save(found, smoke, set_name):
    """Desa el registre d'una cerca acabada, `found`, sencer o gens."""
    json.write(
        _folder(smoke, set_name, found["family"]) / _RECORD.format(seed=found["seed"]),
        found,
    )


def _configurations(found, kept):
    """Torna les configuracions que s'ajusten a una seed, de la millor a la pitjor.

    Cada una porta el seu lloc entre les que s'ajusten. Són les `kept` millors
    diferents del registre de la cerca de la seed, `found`, o, amb `kept` zero, una
    sola sense números, la d'una família que no es cerca.
    """
    if not kept:
        return [{"rank": 0}]
    chosen = []
    for one in found["ranked"]:
        # Un altre punt que puntua fins a l'últim dígit com un de guardat n'és el mateix
        # model, com 900 fulles que les files per fulla deixen en 200.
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
    """Fa a stderr una pregunta de sí o no, i torna cert per `y` i fals per `n`.

    Llegeix la resposta d'stdin, en majúscula o en minúscula, i torna a fer la pregunta
    a qualsevol altra. Torna `None` si l'entrada s'acaba sense cap resposta.
    """
    while True:
        line = sys.asked(question)
        if not line:
            return None
        answer = line.strip().lower()
        if answer in ("y", "n"):
            return answer == "y"
