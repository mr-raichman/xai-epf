"""Els registres de les cerques i de les passades, i el fitxer de cada model ajustat."""

import collections

import numpy as np

from epf import Refusal, paths
from epf.contract import matrix
from epf.outside import hashlib

# El que surt d'ajustar una família en una seed i una configuració: la predicció i el
# preu de les files de prova en el mateix ordre, el que es desa de l'explicació, el
# pitjor residu de l'explicació contra la predicció que explica, amb el marge que li
# toca, i, de les explicades, les sumes que es tornen a fer sobre el fitxer desat. Un
# banc de comparació no explica res i deixa el residu a zero, que el seu fitxer també
# desa.
Fitted = collections.namedtuple(
    "Fitted",
    "predicted actual arrays gap tolerance stored",
    defaults=(0.0, None, None),
)

# Per què s'ha aturat un ajust, en les paraules del fitxer dels processos de la passada.
STOPPED = {
    "patience": "aturat per la paciència",
    "ceiling": "aturat pel sostre",
    "tolerance": "aturat per la tolerància",
}

# Com es diu cada empremta que no és la d'ara, la que va començar la passada o la
# seva continuació. La del dataset es desa i no s'hi compara: un dataset nou amb una
# sèrie d'un altre information set no canvia les matrius d'aquest.
DIFFERENT = {
    "code": "un altre codi",
    "matrices": "unes altres matrius",
    "environment": "unes altres biblioteques",
}


def _code(package):
    """Torna l'empremta d'un paquet, la SHA-256 de tots els seus fitxers `.py`.

    Cada fitxer hi entra en l'ordre del seu camí dins del paquet, escrit amb `/`, i amb
    aquest camí al davant. Els finals de línia de Windows hi entren com els de Linux,
    perquè una mateixa còpia doni la mateixa empremta als dos sistemes; qualsevol altre
    canvi, en un comentari també, la canvia.
    """
    found = {
        path.relative_to(package).as_posix(): path for path in package.rglob("*.py")
    }
    return hashlib.hexdigest(
        chunk
        for name in sorted(found)
        for chunk in (
            name.encode() + b"\n",
            found[name].read_bytes().replace(b"\r\n", b"\n") + b"\n",
        )
    )


def _environment(lock):
    """Torna l'empremta de les biblioteques, la SHA-256 de `uv.lock`.

    Els finals de línia de Windows hi entren com els de Linux.
    """
    return hashlib.hexdigest([lock.read_bytes().replace(b"\r\n", b"\n")])


def fingerprints(built):
    """Torna les empremtes del codi, del dataset, de les matrius i de les biblioteques.

    La del dataset és la que desa `output/data/dataset.json`, i la de les matrius, la
    de `built`, com la fa `matrix.fingerprint`.
    """
    from epf.outside import json

    dataset = json.read(paths.DATASET_RECORD)["dataset"]
    return {
        "code": _code(paths.PACKAGE),
        "dataset": dataset,
        "matrices": matrix.fingerprint(built),
        "environment": _environment(paths.LOCK),
    }


def _refuse_changed(started, built):
    """Refusa una tasca si el codi, les matrius o les biblioteques no són els d'abans.

    `started` són les empremtes amb què va començar la passada o la seva continuació, i
    `built` les matrius que la tasca ha fet. Una edició o unes altres matrius a mitja
    passada hi entrarien mentre els registres diuen les d'abans.
    """
    now = fingerprints(built)
    then = [other for name, other in DIFFERENT.items() if now[name] != started[name]]
    if then:
        raise Refusal(f"la passada es va començar amb {' i '.join(then)}")


def built_for(set_name, started):
    """Torna les matrius de l'information set `set_name` que fa una tasca.

    Les fa del dataset, i refusa la tasca com `_refuse_changed` amb les empremtes
    `started`.
    """
    from epf import information

    built = matrix.matrices(matrix.series(), information.resolved(set_name))
    _refuse_changed(started, built)
    return built


def _days(index):
    """Torna els dies d'un índex com a `datetime64[D]`."""
    return index.to_numpy().astype("datetime64[D]")


def fitted_files(folder):
    """Torna el fitxer de cada model ajustat d'una família, per `(seed, configuració)`.

    En ordre de seed i de configuració, del primer de la primera seed, la seva millor.
    """
    found = {
        tuple(int(part) for part in path.stem.split("_")[1:]): path
        for path in folder.glob(paths.MODEL.format(seed="*", rank="*"))
    }
    return dict(sorted(found.items()))


def priced(fitted, built, days):
    """Torna un model ajustat amb la predicció en preu, si les matrius tenen referència.

    `days` són els dies de prova, cada un amb les seves 24 hores en ordre a la predicció
    de `fitted`, la distància a la referència del seu dia. La predicció en preu és la
    suma, el preu real el de les matrius, `built`, i el model ajustat desa la referència
    de cada fila. Sense referència, torna `fitted` tal qual.
    """
    from epf.parameters import HOURS_PER_DAY

    if built.reference is None:
        return fitted
    reference = np.repeat(built.reference.loc[days].to_numpy(), HOURS_PER_DAY)
    return fitted._replace(
        predicted=reference + np.asarray(fitted.predicted, dtype=np.float64),
        actual=built.actual.loc[days].to_numpy().ravel(),
        arrays=fitted.arrays | {"reference": reference},
    )


def save_model(path, parts, explained, fitted, rank):
    """Comprova, puntua i desa un model ajustat, `fitted`, amb la seva partició.

    Un fitxer amb nom és sempre un model ajustat sencer i, d'una família explicada, un
    que torna el que explica: l'explicació ha de tornar la predicció abans d'escriure'l,
    i les sumes es tornen a fer sobre el que s'ha escrit; un que no ho fa es refusa.
    `explained` són els dies explicats, i `None` en una família que no explica res, que
    no en desa cap ni es comprova. Les puntuacions són l'R² i el MAE. Les taules de més
    d'una dimensió es desen en `float32`. `rank` és el lloc de la configuració.
    """
    from epf.contract.explanation import read_back
    from epf.contract.scored import scored

    if explained is not None:
        _check(fitted, rank)
    scores = scored(fitted.predicted, fitted.actual)
    arrays = {f"days_{part}": _days(days) for part, days in parts._asdict().items()}
    if explained is not None:
        arrays["days_explained"] = _days(explained)
    arrays |= {
        "rank": rank,
        # La xarxa neuronal la dona en `float32`: un sol tipus a totes les famílies.
        "predicted": np.asarray(fitted.predicted, dtype=np.float64),
        "actual": fitted.actual,
        "gap": fitted.gap,
        **scores,
    }
    for name, value in fitted.arrays.items():
        value = np.asarray(value)
        arrays[name] = (
            value.astype(np.float32)
            if value.dtype.kind == "f" and value.ndim > 1
            else value
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = paths.partial(path)
    with open(partial, "wb") as handle:
        np.savez(handle, **arrays)
    if fitted.stored is not None:
        distance, margin = read_back(partial, fitted.stored, fitted.tolerance)
        # `not ... <=` i no `>`, perquè un NaN també es refusi.
        if not distance <= margin:
            raise Refusal(
                f"l'explicació desada de la configuració {rank} no torna la predicció: "
                f"se n'allunya {distance:.2g}, més que el marge de {margin:.2g}"
            )
    partial.replace(path)


def _check(fitted, rank):
    """Refusa un model ajustat si la seva explicació no torna la predicció.

    La base més les contribucions no se'n pot allunyar més que el marge del seu espai,
    `fitted.tolerance`. `rank` és el lloc de la configuració, que diu el missatge.
    """
    if fitted.gap > fitted.tolerance:
        raise Refusal(
            f"l'explicació de la configuració {rank} no torna la predicció: se "
            f"n'allunya {fitted.gap:.2g}, més que el marge de {fitted.tolerance:.2g}"
        )
