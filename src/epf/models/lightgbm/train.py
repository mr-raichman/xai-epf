"""L'arbre, LightGBM sobre la matriu per hora, i la seva passada.

Un sol model per a les 24 hores, que rep l'hora com a columna.
"""

import numpy as np

from epf.models.hyperparameters import (
    MIN_CHILD_WEIGHT,
    MOST_TREES,
    PATIENCE_TREES,
    SUBSAMPLE_FREQ,
)
from epf.models.lightgbm.hyperparameters import NAME
from epf.parameters import THREADS, seeded

# La família, com la planifica una passada: tots els números fixos que llegeixen els
# seus trials i els seus ajustos, i les `BEST` millors diferents de cada seed de la seva
# pròpia cerca.
FAMILIES = {
    NAME: {
        "fixed": {
            "most_trees": MOST_TREES,
            "patience": PATIENCE_TREES,
            "subsample_freq": SUBSAMPLE_FREQ,
            "min_child_weight": MIN_CHILD_WEIGHT,
            "threads": THREADS,
        },
        "kept": "BEST",
        "searched_as": NAME,
        "ljung_box_tested": True,
        "interpreted": True,
        "benchmark": False,
    }
}


def fit_rows(
    X,
    y,
    point,
    trees,
    seed,
    validation=None,
    predicting=(),
    explaining=None,
    interacting=None,
):
    """Ajusta un model d'un punt de la graella amb les files donades, i el fa dir.

    `seed` és la de la partició, d'on surt la de l'ajust. Sense `validation` fa
    `trees` arbres, ni un més ni un menys. Amb `validation`, una parella `(X, y)`,
    `trees` és el sostre, i l'early stopping atura l'entrenament quan porta
    `PATIENCE_TREES` arbres sense millorar, i el model es queda amb el millor. Cada
    crida fa un regressor nou, de manera que cap ajust no hereta res de l'anterior. El
    model no es desa: torna els arbres amb què es queda, la predicció de cada `X` de
    `predicting`, i, amb `explaining`, l'atribució de la predicció de les seves files
    i, amb `interacting`, les interaccions de les d'aquestes.
    """
    from epf.outside import lightgbm

    return lightgbm.fitted(
        X,
        y,
        point,
        trees,
        seeded("fit", seed),
        SUBSAMPLE_FREQ,
        MIN_CHILD_WEIGHT,
        THREADS,
        validation=validation,
        patience=PATIENCE_TREES,
        predicting=predicting,
        explaining=explaining,
        interacting=interacting,
    )


def _stopped(trees):
    """Torna per què s'atura un ajust que es queda `trees` arbres, i quants en fa.

    Per `"ceiling"`, `MOST_TREES`, si amb `PATIENCE_TREES` arbres més el passaria, i si
    no per `"patience"`.
    """
    if trees + PATIENCE_TREES > MOST_TREES:
        return "ceiling", MOST_TREES
    return "patience", trees + PATIENCE_TREES


def said(trees):
    """Torna com s'ha aturat un ajust que es queda `trees` arbres, en una línia."""
    from epf.contract.record import STOPPED

    why, grown = _stopped(trees)
    return f"{grown} arbres, el millor el {trees}; {STOPPED[why]}"


def fitted(X, y, groups, parts, explained, seed, numbers, with_interactions):
    """Ajusta l'arbre d'una configuració i n'explica les files dels dies explicats.

    L'early stopping l'atura quan la validació deixa de millorar. Amb
    `with_interactions`, explica també les interaccions d'una mostra de
    `INTERACTION_ROWS` d'aquelles files. `groups` és el grup de cada columna de `X`, i
    `numbers` el punt de la configuració.
    """
    from epf.contract.explanation import PRICE_UNITS, TOLERANCE
    from epf.contract.record import Fitted
    from epf.models.lightgbm import attribution
    from epf.parameters import INTERACTION_ROWS

    training, validation, test, shown = (
        X.index.isin(days) for days in (*parts, explained)
    )
    if with_interactions:
        count = int(shown.sum())
        sample = np.sort(
            np.random.default_rng(seeded("interactions", seed)).choice(
                count, min(INTERACTION_ROWS, count), replace=False
            )
        )
    fit = fit_rows(
        X[training],
        y[training],
        numbers,
        MOST_TREES,
        seed,
        validation=(X[validation], y[validation]),
        predicting=(X[shown], X[test]),
        explaining=X[shown],
        interacting=X[shown].iloc[sample] if with_interactions else None,
    )
    values, base = fit.attribution
    shown_predicted, test_predicted = fit.predictions
    # La base més les contribucions torna la predicció.
    gap = np.abs(base + values.sum(axis=1) - shown_predicted).max()
    arrays = {
        "columns": np.array(X.columns, dtype=str),
        "groups": groups,
        "inputs": X[shown].to_numpy(),
        "unit": PRICE_UNITS,
        "values": values,
        "base": base,
        "trees": fit.trees,
    }
    if with_interactions:
        # Cada fila d'interaccions torna la contribució de la seva columna.
        gap = max(gap, np.abs(fit.interactions.sum(axis=2) - values[sample]).max())
        arrays |= {"interaction_rows": sample, "interactions": fit.interactions}
    return Fitted(
        test_predicted,
        y[test].to_numpy(),
        arrays,
        gap,
        TOLERANCE,
        stored=lambda found: attribution.sums(found, with_interactions),
    )


def train(family, folder, seed, configuration, explained_days, built):
    """Ajusta, comprova, puntua i desa una configuració del pla d'una seed.

    `explained_days` són els dies de prova que s'expliquen, tots amb `None`, i `built`
    les matrius de la passada. Torna com s'ha aturat l'ajust, com `said`.
    """
    from epf import paths
    from epf.contract import matrix
    from epf.contract.explanation import group
    from epf.contract.record import priced, save_model

    X, y = built.hourly
    groups = np.array([group(column, built.information) for column in X.columns])
    parts = matrix.partition(built, seed)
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
    path = folder / paths.MODEL.format(seed=seed, rank=rank)
    save_model(path, parts, explained, found, rank)
    return said(int(found.arrays["trees"]))
