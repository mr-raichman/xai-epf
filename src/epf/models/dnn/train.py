"""La passada de la xarxa neuronal."""

from epf.models.dnn import network
from epf.models.explanation_sum import summed


def _fitted(X, y, parts, explained, seed, numbers, information_set):
    """Ajusta la xarxa d'una configuració i n'explica les files explicades.

    Explica la predicció de cada hora contra els dies d'entrenament, cada columna en el
    seu grup de l'information set resolt `information_set`.
    """
    import numpy as np

    from epf.contract.units import PRICE_UNITS
    from epf.models.additivity_tolerance import TOLERANCE
    from epf.models.column_group import group
    from epf.models.dnn import attribution
    from epf.models.fitted_model import Fitted

    training, validation, test, shown = (
        X.index.isin(days) for days in (*parts, explained)
    )
    fit = network.fit_rows(
        (X[training], y[training]),
        (X[validation], y[validation]),
        numbers,
        seed,
        predicting=(X[shown], X[training], X[test]),
        explaining=(X[training], X[shown]),
    )
    explanation = attribution.explained(X[shown], fit.explanation)
    shown_predicted, training_predicted, test_predicted = fit.predictions
    # La base més les contribucions torna la predicció de cada fila, i la base és la
    # mitjana de la predicció sobre tots els dies d'entrenament. Tot en `float64`: en
    # `float32`, la mitjana d'un miler de dies se'n va més que el marge.
    total, _ = summed(explanation.base, explanation.values, 1)
    gap = max(
        np.abs(total - shown_predicted).max(),
        np.abs(
            explanation.base - training_predicted.mean(axis=0, dtype=np.float64)
        ).max(),
    )
    return Fitted(
        test_predicted.ravel(),
        y[test].to_numpy().ravel(),
        {
            "columns": np.array(explanation.columns),
            "groups": np.array(
                [group(column, information_set) for column in explanation.columns]
            ),
            "inputs": explanation.inputs,
            "unit": PRICE_UNITS,
            "values": explanation.values,
            "base": explanation.base,
            "epochs": fit.epoch,
        },
        gap,
        TOLERANCE,
        stored=_sums,
    )


def train(family, folder, seed, configuration, explained_days, built):
    """Ajusta, comprova, puntua i desa una configuració del pla d'una seed.

    `explained_days` són els dies de prova que s'expliquen, tots amb `None`, i `built`
    les matrius de la passada. Torna com s'ha aturat l'ajust, en una línia.
    """
    from epf import family_files
    from epf.contract import partition
    from epf.contract.record import save_model
    from epf.models.priced import priced
    from epf.models.stop_reasons import STOPPED

    X, y = built.daily
    parts = partition.partition(built, seed)
    explained = parts.test if explained_days is None else parts.test[:explained_days]
    rank = configuration["rank"]
    fitted = priced(
        _fitted(
            X, y, parts, explained, seed, configuration["numbers"], built.information
        ),
        built,
        parts.test,
    )
    path = folder / family_files.MODEL.format(seed=seed, rank=rank)
    save_model(path, parts, explained, fitted, rank)
    epochs = int(fitted.arrays["epochs"])
    why, ran = network.stopped(epochs, configuration["numbers"]["batch"])
    return f"{ran} èpoques, la millor la {epochs}; {STOPPED[why]}"


def _sums(found):
    """Torna la suma de la xarxa neuronal sobre el seu fitxer, `found`.

    La base més les contribucions, contra la predicció de prova dels dies explicats. La
    de la base contra la mitjana dels dies d'entrenament només es fa a la passada: el
    fitxer no en desa la predicció.
    """
    from epf.hours_per_day import HOURS_PER_DAY
    from epf.models.explained_prediction import explained_prediction

    total, magnitude = summed(found["base"], found["values"], 1)
    return [
        (
            total.ravel(),
            magnitude.ravel(),
            explained_prediction(found, HOURS_PER_DAY),
        )
    ]
