"""The network, the point network of Marcjasz et al. (2023).

The fit, on the daily matrix; the network is built as in the article's code.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from xai_epf.run.hyperparameters import EPOCHS
from xai_epf.shared.network_fit import NetworkFit


def _patience_at(batch: int) -> int:
    """Return the patience of the early stopping in epochs at a batch of `batch` days.

    They are the epochs that make as many updates of the weights as `PATIENCE_EPOCHS`
    epochs at `PATIENCE_BATCH`.
    """
    from xai_epf.run.hyperparameters import PATIENCE_BATCH, PATIENCE_EPOCHS

    return PATIENCE_EPOCHS * batch // PATIENCE_BATCH


def stopped(epochs: int, batch: int) -> tuple[str, int]:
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
    scoring: Sequence[tuple[pd.DataFrame, pd.DataFrame]],
    predicting: Sequence[pd.DataFrame],
    explaining: Sequence[tuple[pd.DataFrame, pd.DataFrame]],
) -> NetworkFit:
    """Fit a network with `train`, with early stopping on `validate`, and have it say.

    Both are pairs `(X, y)`. The batch is that of `tuned`, and the patience, that of
    this batch. It fixes all the global seeds with that of the fit of the partition
    `seed`. The network is that of the epochs of the best, and is not saved: it returns
    the best epoch, counted from 1, Keras's loss of each pair of `scoring`, as
    `validate`, the prediction of each `X` of `predicting`, `(rows, 24)`, and of each
    pair `(background, X)` of `explaining`, the attribution of the prediction of `X`
    against the mean of that of `background`.
    """
    from xai_epf.outside import keras
    from xai_epf.run.shared.dnn.inputs import inputs
    from xai_epf.shared.seeded import seeded

    return keras.fitted(
        _arrays(*train),
        _arrays(*validate),
        tuned["hidden"],
        tuned["activation"],
        tuned["learning_rate"],
        tuned["batch"],
        EPOCHS,
        _patience_at(tuned["batch"]),
        seeded("fit", seed),
        scoring=[_arrays(*rows) for rows in scoring],
        predicting=[inputs(X).to_numpy() for X in predicting],
        explaining=[
            (inputs(background).to_numpy(), inputs(X).to_numpy())
            for background, X in explaining
        ],
    )


def _arrays(X: pd.DataFrame, y: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return the network's inputs of the rows `X`, and their prices, as arrays."""
    from xai_epf.run.shared.dnn.inputs import inputs

    return inputs(X).to_numpy(), y.to_numpy(dtype=float)
