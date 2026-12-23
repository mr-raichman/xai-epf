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
    """Fit a model of a point of the grid with the given rows, and have it say.

    `seed` is that of the partition, from which that of the fit comes. Without
    `validation` it makes `trees` trees, not one more nor one less. With `validation`, a
    pair `(X, y)`, `trees` is the ceiling, and early stopping stops the training when it
    has gone `PATIENCE_TREES` trees without improving, and the model keeps the best.
    Each call makes a new regressor, so that no fit inherits anything from the one
    before. The model is not saved: it returns the trees it keeps, the prediction of
    each `X` of `predicting`, and, with `explaining`, the attribution of the prediction
    of its rows and, with `interacting`, the interactions of those of these.
    """
    from epf.outside import lightgbm
    from epf.parameters import THREADS
    from epf.run.hyperparameters import MIN_CHILD_WEIGHT, PATIENCE_TREES, SUBSAMPLE_FREQ
    from epf.shared.seeded import seeded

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
