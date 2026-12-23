"""What a search's study keeps, of the search and of each of its trials, by their names.

Of the search, what it was made on, the information set, the matrix's columns, the
split and the days a seed deals to each part, its space, its fixed numbers and its
`PROJECT_SEED`: a search goes on over other code or other libraries, and never over
other matrices, other rows, another space, other fixed numbers or another
`PROJECT_SEED`. Of each trial, its numbers, where its fit stopped, the machine's load
and the fingerprints of what made it. Once a seed has all its trials, its record holds
them all, from the best, in the form a fit takes them.
"""

from epf.shared import writable
from epf.parameters import PROJECT_SEED


def _dealt(seed, built):
    """Torna la SHA-256 dels dies que una seed reparteix a cada part, en ISO.

    Les parts són l'entrenament, la validació i la prova de la partició de les matrius
    `built`.
    """
    from epf.run.shared import partition
    from epf.outside import hashlib, json

    parts = partition.partition(built, seed)
    return hashlib.hexdigest(
        [json.encoded([days.strftime("%Y-%m-%d").tolist() for days in parts])]
    )


def _made_on(columns, built, seed):
    """Torna les files de la cerca d'una seed.

    Són l'information set de les matrius `built`, les columnes de la matriu, `columns`,
    la partició, sense els seus dies suprimits, i els dies que la seed hi reparteix.
    """
    from epf.shared.information_sets.information import recorded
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


def opened(store, family, searcher, seed, columns, built, matrices):
    """Torna el study d'una família en una seed, i el crea si encara no hi és.

    `searcher` és el `Searcher` del model de la família, `columns` les columnes de la
    matriu sobre la qual es cerca, `built` les matrius d'ara i `matrices` la seva
    empremta. Refusa un study fet d'una altra manera, com diu `made_otherwise`. D'una
    graella, torna a posar a la cua el punt de cada trial fallat sense divergir.
    """
    from epf import Refusal
    from epf.shared import paths
    from epf.outside import optuna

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


def told(trial, numbers, score, stop, fingerprints):
    """Desa al seu study el resultat d'un trial i el dona per acabat.

    Hi desa els números, on s'ha aturat l'ajust, `stop`, cada valor pel seu nom, la
    càrrega de la màquina i les empremtes, `fingerprints`, del codi, del dataset, de les
    matrius i de les biblioteques que el fan. Un trial sense una puntuació finita ha
    divergit: el dona per fallat, marcat, i diu si ho ha fet.
    """
    import math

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
