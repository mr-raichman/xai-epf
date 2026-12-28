"""A configuration of the elastic net fitted, with its attribution."""

from typing import Any

import pandas as pd

from xai_epf.passes.models.family import Fitted, Rows, Stop


def fitted(
    training: Rows,
    _validation: Rows,
    test: pd.DataFrame,
    explained: pd.DataFrame,
    _price: pd.DataFrame,
    _seed: int,
    numbers: dict[str, Any],
    _rank: int,
) -> Fitted:
    import numpy as np

    from xai_epf.passes.models.elastic_net import regression
    from xai_epf.passes.models.family import Attribution
    from xai_epf.units import TRANSFORMED_UNITS

    model = regression.fit_rows(
        regression.prepared(training), numbers["penalty"], numbers["mixing"]
    )
    values, base, transformed = regression.attribute_rows(model, explained)
    iterations = regression.iterations(model)
    return Fitted(
        regression.predict_rows(model, test).to_numpy(),
        {"iterations": np.array(iterations)},
        _stopped(iterations),
        Attribution(
            np.array(values.columns, dtype=str),
            explained[values.columns].to_numpy(),
            TRANSFORMED_UNITS,
            values.to_numpy(),
            base.to_numpy(),
            transformed.to_numpy(),
        ),
    )


def _stopped(iterations: list[int]) -> Stop:
    """Return why the models of the hours stopped, from the iterations of each."""
    from xai_epf.passes.models.elastic_net.hyperparameters import MAX_ITER

    most = max(iterations)
    return Stop("ceiling" if most >= MAX_ITER else "tolerance", most, "iteration")
