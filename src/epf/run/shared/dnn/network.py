"""The network, the point network of Marcjasz et al. (2023).

The fit, on the daily matrix; the network is built as in the article's code.
"""

from collections.abc import Sequence
from typing import Any

import pandas as pd

from epf.run.hyperparameters import EPOCHS


def _patience_at(batch):
    """Return the patience of the early stopping in epochs at a batch of `batch` days.

    They are the epochs that make as many updates of the weights as `PATIENCE_EPOCHS`
    epochs at `PATIENCE_BATCH`.
    """
    from epf.run.hyperparameters import PATIENCE_BATCH, PATIENCE_EPOCHS

    return PATIENCE_EPOCHS * batch // PATIENCE_BATCH


def stopped(epochs, batch):
    """Return why a fit that keeps the epoch `epochs` stops, and how many it makes.

    By `"ceiling"`, `EPOCHS`, if with the patience of its batch, `batch`, it would pass
    it, and if not by `"patience"`.
    """
    if epochs + _patience_at(batch) > EPOCHS:
        return "ceiling", EPOCHS
    return "patience", epochs + _patience_at(batch)


def fit_rows(
    train: tuple[pd.DataFrame, pd.DataFrame],
    validate: tuple[pd.DataFrame, pd.DataFrame],
    tuned: dict[str, Any],
    seed: int,
    predicting: Sequence[pd.DataFrame],
    explaining: tuple[pd.DataFrame, pd.DataFrame] | None,
    *,
    scoring: bool,
):
    """Fit a network with `train`, with early stopping on `validate`, and have it say.

    Both are pairs `(X, y)`. The batch is that of `tuned`, and the patience, that of
    this batch. It fixes all the global seeds with that of the fit of the partition
    `seed`. The network is that of the epochs of the best, and is not saved: it returns
    the best epoch, counted from 1, the prediction of each `X` of `predicting`,
    `(rows, 24)`, and, with `explaining`, a pair `(background, X)`, the attribution of
    the prediction of `X` against the mean of that of `background`, and, with `scoring`,
    Keras's validation loss.
    """
    from epf.outside import keras
    from epf.run.shared.dnn.inputs import inputs
    from epf.shared.seeded import seeded

    (X, y), (X_validate, y_validate) = train, validate
    return keras.fitted(
        (inputs(X).to_numpy(), y.to_numpy(dtype=float)),
        (inputs(X_validate).to_numpy(), y_validate.to_numpy(dtype=float)),
        tuned["hidden"],
        tuned["activation"],
        tuned["learning_rate"],
        tuned["batch"],
        EPOCHS,
        _patience_at(tuned["batch"]),
        seeded("fit", seed),
        predicting=[inputs(rows).to_numpy() for rows in predicting],
        explaining=None
        if explaining is None
        else tuple(inputs(rows).to_numpy() for rows in explaining),
        scoring=scoring,
    )
