"""A configuration of the network fitted, with its attribution."""

from typing import Any

import pandas as pd

from xai_epf.passes.models.family import Fitted, Rows


def fitted(
    training: Rows,
    validation: Rows,
    test: pd.DataFrame,
    explained: pd.DataFrame,
    _price: pd.DataFrame,
    seed: int,
    numbers: dict[str, Any],
    _rank: int,
) -> Fitted:
    """Fit a network and explain each hour's prediction against the training days.

    As the network does not scale what it predicts, the attribution comes out already in
    EUR/MWh.
    """
    import numpy as np

    from xai_epf.passes.models.dnn import network
    from xai_epf.passes.models.family import Attribution
    from xai_epf.units import PRICE_UNITS

    fit = network.fit_rows(
        training,
        validation,
        numbers,
        seed,
        scoring=(),
        predicting=(explained, training.X, test),
        explaining=((training.X, explained),),
    )
    explained_predicted, training_predicted, test_predicted = fit.predictions
    ((values, base),) = fit.attributions
    inputs = network.inputs(explained)
    return Fitted(
        test_predicted.ravel(),
        {"epochs": fit.epoch},
        network.stopped(fit.epoch, numbers["batch"]),
        Attribution(
            np.array(list(inputs.columns)),
            inputs.to_numpy(),
            PRICE_UNITS,
            values,
            base,
            explained_predicted,
            # In `float64`: in `float32`, the mean of a thousand days strays further
            # than the margin.
            training_predicted.mean(axis=0, dtype=np.float64),
        ),
    )
