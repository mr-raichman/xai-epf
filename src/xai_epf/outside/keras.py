"""The neural network's layers and its fitting: Keras, with early stopping.

A network lives for one call: it is fitted, asked what the caller wants of it and let
go. What it hands up are arrays and numbers, never the network.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from xai_epf.shared.network_fit import NetworkFit

if TYPE_CHECKING:
    import keras


def fitted(
    train: tuple[np.ndarray, np.ndarray],
    validate: tuple[np.ndarray, np.ndarray],
    hidden: Sequence[int],
    activations: Sequence[str],
    learning_rate: float,
    batch: int,
    epochs: int,
    patience: int,
    seed: int,
    scoring: Sequence[tuple[np.ndarray, np.ndarray]],
    predicting: Sequence[np.ndarray],
    explaining: Sequence[tuple[np.ndarray, np.ndarray]],
) -> NetworkFit:
    """Fit a network with `train`, stopping early on `validate`, and tell what it says.

    Both are `(inputs, targets)`, arrays of `(rows, columns)` and `(rows, outputs)`.
    The network has a layer of `hidden[i]` neurons with `activations[i]` for each of
    the hidden ones, and learns `learning_rate`, by `batch` rows an update, at most
    `epochs` epochs, stopping where `patience` epochs go without the validation loss
    improving: it keeps the best epoch's weights. `seed` fixes every random number of
    the fit. Each is returned in order: the loss of each pair of `scoring`, as
    `validate`, the mean absolute error; the prediction of each array of rows in
    `predicting`; and of each pair `(background, rows)` in `explaining`, the attribution
    of the prediction of `rows`, its base the mean prediction on `background`.
    `MemoryError` is raised where the machine has no memory left for it.
    """
    import os

    # Without the lines of information that TensorFlow writes as it loads, before Keras
    # loads it; the warnings and the errors stay.
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")

    import keras

    from xai_epf.outside import shap, tensorflow

    values, targets = train
    keras.utils.set_random_seed(seed)
    try:
        model = _network(
            values.shape[1], targets.shape[1], hidden, activations, learning_rate
        )
        stop = keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=patience, restore_best_weights=True
        )
        model.fit(
            values,
            targets,
            batch_size=batch,
            epochs=epochs,
            validation_data=validate,
            callbacks=[stop],
            verbose=0,
        )
        return NetworkFit(
            stop.best_epoch + 1,
            [float(model.evaluate(*rows, verbose=0)) for rows in scoring],
            [model.predict(rows, verbose=0) for rows in predicting],
            [shap.deep(model, *asked) for asked in explaining],
        )
    except Exception as error:
        if tensorflow.out_of_memory(error):
            raise MemoryError from error
        raise


def _network(
    columns: int,
    outputs: int,
    hidden: Sequence[int],
    activations: Sequence[str],
    learning_rate: float,
) -> "keras.Model":
    """Return the network compiled, of `columns` inputs and `outputs` outputs."""
    import keras

    entry = keras.Input(shape=(columns,))
    # The only scaler, as in the paper's code; what is predicted is not scaled.
    tensor = keras.layers.BatchNormalization()(entry)
    for neurons, activation in zip(hidden, activations, strict=True):
        tensor = keras.layers.Dense(neurons, activation=activation)(tensor)
    model = keras.Model(entry, keras.layers.Dense(outputs)(tensor))
    # The absolute error, the `'mae'` loss of the paper's code.
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=keras.losses.mean_absolute_error,
    )
    return model
