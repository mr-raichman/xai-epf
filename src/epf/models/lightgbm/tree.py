"""The tree, LightGBM on the hourly matrix: one model for the 24 hours.

The hour reaches it as a column.
"""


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
    from epf.models.hyperparameters import (
        MIN_CHILD_WEIGHT,
        PATIENCE_TREES,
        SUBSAMPLE_FREQ,
    )
    from epf.outside import lightgbm
    from epf.parameters import THREADS
    from epf.seeded import seeded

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
