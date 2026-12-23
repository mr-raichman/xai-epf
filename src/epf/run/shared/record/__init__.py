"""The file of a fitted model: checked, scored and written whole or not at all."""

from epf import Refusal


def _days(index):
    """Torna els dies d'un índex com a `datetime64[D]`."""
    return index.to_numpy().astype("datetime64[D]")


def save_model(path, parts, explained, fitted, rank):
    """Comprova, puntua i desa un model ajustat, `fitted`, amb la seva partició.

    Un fitxer amb nom és sempre un model ajustat sencer i, d'una família explicada, un
    que torna el que explica: l'explicació ha de tornar la predicció abans d'escriure'l,
    i les sumes es tornen a fer sobre el que s'ha escrit; un que no ho fa es refusa.
    `explained` són els dies explicats, i `None` en una família que no explica res, que
    no en desa cap ni es comprova. Les puntuacions són l'R² i el MAE. Les taules de més
    d'una dimensió es desen en `float32`. `rank` és el lloc de la configuració.
    """
    import numpy as np

    from epf.shared.whole_files import partial_file
    from epf.run.shared.record.explanation import read_back
    from epf.run.shared.record.scored import scored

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
    partial = partial_file.partial(path)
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
