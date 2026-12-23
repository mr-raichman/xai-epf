"""El que comparteixen les cerques de tots els models.

Optuna desa cada trial en un study SQLite, de manera que una cerca interrompuda continua
on era. Només el procés pare hi escriu: en demana cada trial i en desa el resultat, i
un altre procés l'ajusta. Quan una seed té tots els seus trials, el seu registre els
desa tots, del millor al pitjor, en la forma en què els pren l'ajust, sobre quines
files es van fer, l'information set, les columnes de la matriu, la partició i els seus
dies, amb quina `PROJECT_SEED`, i sobre quin espai i amb quins números fixos. Una cerca
continua sobre un altre codi o unes altres biblioteques, i cada trial en desa les
empremtes, però no sobre unes altres matrius, unes altres files, un altre espai o uns
altres números fixos, ni amb una altra `PROJECT_SEED`. Cada information set té les
seves cerques.
"""

import math
from collections.abc import Callable
from typing import NamedTuple

from epf import paths
from epf.contract import writable
from epf.outside import json, optuna
from epf.parameters import PROJECT_SEED

# Els fitxers d'una cerca, per seed: el study d'Optuna i el registre del que ha triat.
STUDY = "seed_{seed}.db"
RECORD = "seed_{seed}.json"


class Searcher(NamedTuple):
    """What a model's search says, which the search of every model runs the same way.

    The matrix it searches on, `matrix`, `"daily"` or `"hourly"`; its grid, `grid`, or
    `None` where TPE samples `space`; the trials of a search without a grid, `trials`;
    the trials of a wave, `per_wave`; the space and the fixed numbers the study keeps and
    compares, `space` and `fixed`; `drawn`, which gives the numbers of a trial;
    and `trial`, which fits them and scores them.
    """

    matrix: str
    grid: dict | None
    space: dict
    fixed: dict
    drawn: Callable
    trial: Callable
    trials: int | None = None
    per_wave: int = 1


def folder(smoke, set_name, family):
    """Torna la carpeta de la cerca d'una família en un information set.

    La d'assaig si `smoke`.
    """
    return paths.searches(smoke, set_name) / family


def _dealt(seed, built):
    """Torna la SHA-256 dels dies que una seed reparteix a cada part, en ISO.

    Les parts són l'entrenament, la validació i la prova de la partició de les matrius
    `built`.
    """
    from epf.contract import matrix
    from epf.outside import hashlib

    parts = matrix.partition(built, seed)
    return hashlib.hexdigest(
        [json.encoded([days.strftime("%Y-%m-%d").tolist() for days in parts])]
    )


def _made_on(columns, built, seed):
    """Torna les files de la cerca d'una seed.

    Són l'information set de les matrius `built`, les columnes de la matriu, `columns`,
    la partició, sense els seus dies suprimits, i els dies que la seed hi reparteix.
    """
    from epf.information import recorded
    from epf.parameters import DEVELOPMENT, SHARES

    return writable.plain(
        {
            "information": recorded(built.information),
            "columns": list(columns),
            "period": DEVELOPMENT,
            "deleted": list(built.deleted),
            "shares": SHARES,
            "gap": built.information.gap,
            # Els dies mateixos: una altra derivació, o una altra versió de NumPy, en
            # repartiria uns altres amb la mateixa seed.
            "split": _dealt(seed, built),
        }
    )


def made_otherwise(study, columns, built, seed, searcher, matrices):
    """Torna en què es va fer diferent el study d'una seed, o `None` si no ho va fer.

    `columns` són les columnes de la matriu sobre la qual es cerca, `built` les matrius
    d'ara, `searcher` el `Searcher` d'ara, amb l'espai i els números fixos, i `matrices`
    l'empremta de les matrius d'ara. Diferent vol dir sobre unes altres
    files, un altre espai o uns altres números fixos, amb una altra `PROJECT_SEED` o amb
    algun trial d'unes altres matrius: els seus trials no es podrien comparar amb els
    d'ara. Un study que no diu la seva `PROJECT_SEED`, el seu espai o els seus números
    fixos es va fer amb uns altres.
    """
    made = study.attributes()
    if made.get("made_on") != _made_on(columns, built, seed):
        return "sobre altres files"
    if made.get("space") != writable.plain(searcher.space):
        return "sobre un altre espai"
    if made.get("fixed") != writable.plain(searcher.fixed):
        return "amb uns altres números fixos"
    if made.get("PROJECT_SEED") != PROJECT_SEED:
        return "amb una altra PROJECT_SEED"
    found = {
        one.attributes.get("matrices") for one in study.completed() + study.diverged()
    }
    if found - {matrices}:
        return "sobre unes altres matrius"
    return None


def trials(searcher, cap):
    """Torna els trials de la cerca d'un cercador a cada seed.

    Són tots els punts de la seva graella, `grid`, o, sense, els seus `trials`; i com
    a molt `cap`, si no és `None`.
    """
    if searcher.grid is None:
        own = searcher.trials
    else:
        own = math.prod(len(values) for values in searcher.grid.values())
    return own if cap is None else min(own, cap)


def stored(store, family, seed):
    """Torna el study d'una família en una seed que hi ha a `store`, o `None`.

    No el crea mai: sense el fitxer, torna `None`.
    """
    if not store.exists():
        return None
    return optuna.loaded(store, family, seed)


def opened(store, family, searcher, seed, columns, built, matrices):
    """Torna el study d'una família en una seed, i el crea si encara no hi és.

    `searcher` és el `Searcher` del model de la família, `columns` les columnes de la
    matriu sobre la qual es cerca, `built` les matrius d'ara i `matrices` la seva
    empremta. Refusa un study fet d'una altra manera, com diu `made_otherwise`. D'una
    graella, torna a posar a la cua el punt de cada trial fallat sense divergir.
    """
    from epf import Refusal

    study = optuna.created(store, family, seed, searcher.grid)
    if not study.count():
        study.keep("made_on", _made_on(columns, built, seed))
        study.keep("space", writable.plain(searcher.space))
        study.keep("fixed", writable.plain(searcher.fixed))
        study.keep("PROJECT_SEED", PROJECT_SEED)
    why = made_otherwise(study, columns, built, seed, searcher, matrices)
    if why:
        raise Refusal(f"el study es va fer {why}; esborrar {paths.relative(store)}")
    if searcher.grid is not None:
        study.requeue()
    return study


def asked(study, searcher, family):
    """Demana un trial al study i el torna amb els valors que el cercador en treu."""
    trial = study.ask()
    return trial, searcher.drawn(family, trial)


def tried(searcher, family, drawn, X, y, parts, seed):
    """Ajusta els valors d'un trial, `drawn`, i en torna els números i la puntuació.

    S'ajusta amb les files d'entrenament de `parts` i es puntua sobre les de validació,
    i la matriu no n'hi dona cap altra. Els números són els valors en la forma en què
    els pren l'ajust. Torna també on s'ha aturat l'ajust, el que en desa el cercador.
    """
    train, validate = X.index.isin(parts.training), X.index.isin(parts.validation)
    return searcher.trial(
        family, drawn, (X[train], y[train]), (X[validate], y[validate]), seed
    )


def told(trial, numbers, score, stop, fingerprints):
    """Desa al seu study el resultat d'un trial i el dona per acabat.

    Hi desa els números, on s'ha aturat l'ajust, `stop`, cada valor pel seu nom, la
    càrrega de la màquina i les empremtes, `fingerprints`, del codi, del dataset, de les
    matrius i de les biblioteques que el fan. Un trial sense una puntuació finita ha
    divergit: el dona per fallat, marcat, i diu si ho ha fet.
    """
    from epf.outside import os

    attributes = {
        "numbers": writable.plain(numbers),
        **{name: writable.plain(value) for name, value in stop.items()},
        # La càrrega quan el trial torna.
        "load": os.machine_load(),
        **fingerprints,
    }
    if math.isfinite(score):
        trial.tell(attributes, score)
        return False
    # Optuna també falla un trial que rep un NaN, però n'avisa a sobre del bloc i el
    # deixa igual que un d'abandonat.
    trial.fail(attributes, diverged=True)
    return True


def abandoned(trial):
    """Dona per fallat al seu study un trial que no ha tornat cap resultat."""
    trial.fail()


def record(study, family, seed, smoke):
    """Torna el registre d'una cerca acabada, amb tots els seus trials, del millor.

    Els seus `trials` compten també els que han divergit, com la cerca.
    """
    done = sorted(study.completed(), key=lambda one: one.score)
    kept = study.attributes()
    return {
        "family": family,
        "smoke": smoke,
        "seed": seed,
        "trials": len(done) + len(study.diverged()),
        "made_on": kept["made_on"],
        "space": kept["space"],
        "fixed": kept["fixed"],
        "PROJECT_SEED": kept["PROJECT_SEED"],
        "ranked": [
            {
                "numbers": one.attributes["numbers"],
                "score": one.score,
                "trial": one.number,
                "code": one.attributes["code"],
                "dataset": one.attributes["dataset"],
                "matrices": one.attributes["matrices"],
                "environment": one.attributes["environment"],
            }
            for one in done
        ],
    }


def save(found, smoke, set_name):
    """Desa el registre d'una cerca acabada, `found`, sencer o gens."""
    json.write(
        folder(smoke, set_name, found["family"]) / RECORD.format(seed=found["seed"]),
        found,
    )


def copied(store, path):
    """Copia sencer el study de `store` a `path`, si encara no hi és.

    La còpia la fa SQLite, que llegeix el study com qualsevol connexió seva, sencer o
    gens; i s'escriu a `<nom>.part` abans de portar el seu nom.
    """
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = paths.partial(path)
    partial.unlink(missing_ok=True)
    # No els bytes del fitxer, que copiats a mig escriure o amb el diari que els desfà
    # al costat s'obririen sense cap error amb trials a mitges.
    _copy(store, partial)
    partial.replace(path)


def _copy(source, target):
    """Copy the database at `source`, whole or not at all, into the file `target`.

    SQLite reads it as any connection of its own does, so a database being written, or
    with the journal that undoes its half-written changes beside it, is copied as it
    stands once those are undone, and never to a state with trials half there.
    """
    import sqlite3

    from epf.outside import contextlib

    with (
        contextlib.closing(sqlite3.connect(source)) as origin,
        contextlib.closing(sqlite3.connect(target)) as destination,
    ):
        origin.backup(destination)


def configurations(found, kept):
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
