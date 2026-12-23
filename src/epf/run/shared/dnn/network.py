"""La xarxa neuronal, la xarxa de punt de Marcjasz et al. (2023).

L'ajust, sobre la matriu diària; la xarxa es construeix com al codi de l'article.
"""

from epf.run.hyperparameters import EPOCHS


def _patience_at(batch):
    """Torna la paciència de l'early stopping en èpoques a un batch de `batch` dies.

    Són les èpoques que fan tantes actualitzacions dels pesos com `PATIENCE_EPOCHS`
    èpoques a `PATIENCE_BATCH`.
    """
    from epf.run.hyperparameters import PATIENCE_BATCH, PATIENCE_EPOCHS

    return PATIENCE_EPOCHS * batch // PATIENCE_BATCH


def stopped(epochs, batch):
    """Torna per què s'atura un ajust que es queda l'època `epochs`, i quantes en fa.

    Per `"ceiling"`, `EPOCHS`, si amb la paciència del seu batch, `batch`, el passaria,
    i si no per `"patience"`.
    """
    if epochs + _patience_at(batch) > EPOCHS:
        return "ceiling", EPOCHS
    return "patience", epochs + _patience_at(batch)


def fit_rows(
    train,
    validate,
    tuned,
    seed,
    epochs=EPOCHS,
    patience=None,
    predicting=(),
    explaining=None,
    scoring=False,
):
    """Ajusta una xarxa amb `train`, amb early stopping sobre `validate`, i la fa dir.

    Tots dos són parelles `(X, y)`. El batch és el de `tuned`, i `patience`, en èpoques,
    la d'aquest batch si és `None`. Fixa totes les seeds globals amb la de l'ajust de la
    partició `seed`. La xarxa és la de les èpoques de la millor, i no es desa: torna
    la millor època, comptada des d'1, la predicció de cada `X` de `predicting`, `(files,
    24)`, i, amb `explaining`, una parella `(background, X)`, l'atribució de la
    predicció de `X` contra la mitjana de la de `background`, i, amb `scoring`, la
    pèrdua de validació de Keras.
    """
    from epf.run.shared.dnn.inputs import inputs
    from epf.outside import keras
    from epf.shared.seeded import seeded

    (X, y), (X_validate, y_validate) = train, validate
    return keras.fitted(
        (inputs(X).to_numpy(), y.to_numpy(dtype=float)),
        (inputs(X_validate).to_numpy(), y_validate.to_numpy(dtype=float)),
        tuned["hidden"],
        tuned["activation"],
        tuned["learning_rate"],
        tuned["batch"],
        epochs,
        _patience_at(tuned["batch"]) if patience is None else patience,
        seeded("fit", seed),
        predicting=[inputs(rows).to_numpy() for rows in predicting],
        explaining=None
        if explaining is None
        else tuple(inputs(rows).to_numpy() for rows in explaining),
        scoring=scoring,
    )
