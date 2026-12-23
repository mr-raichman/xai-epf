"""The tree, LightGBM on the hourly matrix: one model for the 24 hours.

The hour reaches it as a column.
"""

from collections.abc import Sequence
from typing import Any

import pandas as pd


def fit_rows(
    X: pd.DataFrame,
    y: pd.Series,
    point: dict[str, Any],
    seed: int,
    validation: tuple[pd.DataFrame, pd.Series],
    predicting: Sequence[pd.DataFrame],
    explaining: pd.DataFrame | None,
    interacting: pd.DataFrame | None,
):
    """Fit a model of a point of the grid with the given rows, and have it say.

    `seed` is that of the partition, from which that of the fit comes. Early stopping
    stops the training, before `MOST_TREES`, when it has gone `PATIENCE_TREES` trees
    without improving on `validation`, a pair `(X, y)`, and the model keeps the best.
    Each call makes a new regressor, so that no fit inherits anything from the one
    before. The model is not saved: it returns the trees it keeps, the prediction of
    each `X` of `predicting`, and, with `explaining`, the attribution of the prediction
    of its rows and, with `interacting`, the interactions of those of these.
    """
    from epf.outside import lightgbm
    from epf.parameters import THREADS
    from epf.run.hyperparameters import (
        MIN_CHILD_WEIGHT,
        MOST_TREES,
        PATIENCE_TREES,
        SUBSAMPLE_FREQ,
    )
    from epf.shared.seeded import seeded

    return lightgbm.fitted(
        X,
        y,
        point,
        MOST_TREES,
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
