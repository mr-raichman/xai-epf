"""The network itself: its inputs, its layers and how it is fitted, with Keras.

It is built as in the article's code, on the daily matrix. A network lives for one call:
it is fitted, asked what the caller wants of it and let go.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import pandas as pd

from xai_epf.passes.models.dnn.hyperparameters import EPOCHS
from xai_epf.passes.models.family import Rows, Stop

if TYPE_CHECKING:
    import keras


class NetworkFit(NamedTuple):
    """The epoch it keeps, counted from 1, and what was asked of it.

    Of each rows asked, the loss, the prediction and the attribution, the contributions
    and the base, each in the order asked.
    """

    epoch: int
    losses: list[float]
    predictions: list[np.ndarray]
    attributions: list[tuple[np.ndarray, np.ndarray]]


def inputs(X: pd.DataFrame) -> pd.DataFrame:
    """Return the network's inputs, `X` with `DAY_OF_WEEK` for the seven dummies."""
    from xai_epf.columns import DAY_OF_WEEK, DAY_OF_WEEK_COLUMNS

    found = X.drop(columns=DAY_OF_WEEK_COLUMNS).astype(float)
    # The day of the week of the day predicted, from Monday 0 to Sunday 6, in a single
    # column as in the article's code, which by mistake puts a function of the row
    # number there.
    found.insert(
        0, DAY_OF_WEEK, X[DAY_OF_WEEK_COLUMNS].to_numpy().argmax(axis=1).astype(float)
    )
    return found


def stopped(epoch: int, batch: int) -> Stop:
    """Return why a fit at a batch of `batch` days that keeps `epoch` stops.

    By the ceiling where, with the patience of its batch, it would pass it.
    """
    made = epoch + _patience_at(batch)
    if made > EPOCHS:
        return Stop("ceiling", EPOCHS, "epoch", epoch)
    return Stop("patience", made, "epoch", epoch)


def _patience_at(batch: int) -> int:
    """Return the patience of the early stopping in epochs at a batch of `batch` days.

    They are the epochs that make as many updates of the weights as `PATIENCE_EPOCHS`
    epochs at `PATIENCE_BATCH`.
    """
    from xai_epf.passes.models.dnn.hyperparameters import (
        PATIENCE_BATCH,
        PATIENCE_EPOCHS,
    )

    return PATIENCE_EPOCHS * batch // PATIENCE_BATCH


def fit_rows(
    training: Rows,
    validation: Rows,
    numbers: dict[str, Any],
    seed: int,
    scoring: Sequence[Rows],
    predicting: Sequence[pd.DataFrame],
    explaining: Sequence[tuple[pd.DataFrame, pd.DataFrame]],
) -> NetworkFit:
    """Fit a network of `numbers`, stopping early on `validation`, and have it say.

    It keeps the best epoch's weights. Every random number of the fit comes from the
    partition's `seed`. It says the loss of each rows of `scoring`, the mean absolute
    error; the prediction of each `X` of `predicting`, `(rows, 24)`; and of each pair
    `(background, X)` of `explaining`, the attribution of the prediction of `X`, its
    base the mean of that of `background`. `MemoryError` is raised where the machine has
    no memory left for it.
    """
    import os

    # Without the lines of information that TensorFlow writes as it loads, before Keras
    # loads it; the warnings and the errors stay.
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")

    import keras

    from xai_epf.outside import shap
    from xai_epf.seeds import seeded

    values, targets = _arrays(training)
    keras.utils.set_random_seed(seeded("fit", seed))
    try:
        model = _network(
            values.shape[1],
            targets.shape[1],
            numbers["hidden"],
            numbers["activation"],
            numbers["learning_rate"],
        )
        stop = keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=_patience_at(numbers["batch"]),
            restore_best_weights=True,
        )
        model.fit(
            values,
            targets,
            batch_size=numbers["batch"],
            epochs=EPOCHS,
            validation_data=_arrays(validation),
            callbacks=[stop],
            verbose=0,
        )
        return NetworkFit(
            stop.best_epoch + 1,
            [float(model.evaluate(*_arrays(rows), verbose=0)) for rows in scoring],
            [model.predict(inputs(X).to_numpy(), verbose=0) for X in predicting],
            [
                shap.deep(model, inputs(background).to_numpy(), inputs(X).to_numpy())
                for background, X in explaining
            ],
        )
    except Exception as error:
        if _out_of_memory(error):
            raise MemoryError from error
        raise


def _arrays(rows: Rows) -> tuple[np.ndarray, np.ndarray]:
    """Return the network's inputs of some rows, and what is predicted, as arrays."""
    return inputs(rows.X).to_numpy(), rows.y.to_numpy(dtype=float)


def _network(
    columns: int,
    outputs: int,
    hidden: Sequence[int],
    activations: Sequence[str],
    learning_rate: float,
) -> "keras.Model":
    """Return the network compiled, of `columns` inputs and `outputs` outputs.

    It has a layer of `hidden[i]` neurons with `activations[i]` for each hidden one.
    """
    import keras

    entry = keras.Input(shape=(columns,))
    # The only scaler, as in the article's code; what is predicted is not scaled.
    tensor = keras.layers.BatchNormalization()(entry)
    for neurons, activation in zip(hidden, activations, strict=True):
        tensor = keras.layers.Dense(neurons, activation=activation)(tensor)
    model = keras.Model(entry, keras.layers.Dense(outputs)(tensor))
    # The absolute error, the `'mae'` loss of the article's code.
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=keras.losses.mean_absolute_error,
    )
    return model


def _out_of_memory(error: Exception) -> bool:
    """Say whether `error` is that of memory TensorFlow asked for and could not have."""
    import tensorflow as tf

    return isinstance(error, tf.errors.ResourceExhaustedError)
