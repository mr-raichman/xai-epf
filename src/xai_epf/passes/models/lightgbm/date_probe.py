"""The tree with a day counter, which tells how much one that knows the date gains.

With a shuffled partition, a held-out week lies between training weeks, and a model that
knows how to place a row in time can interpolate the period's level instead of reading
it from the input, the reason why Trebbien et al. (2023) take the CO2 out of it: the
share of the attribution the counter takes, and what it takes off the error, say how
much it does so.
"""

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
    from xai_epf.passes.models.lightgbm.fit import fitted_and_explained

    return fitted_and_explained(
        Rows(_with_counter(training.X), training.y),
        Rows(_with_counter(validation.X), validation.y),
        _with_counter(test),
        _with_counter(explained),
        seed,
        numbers,
        with_interactions=False,
    )


def _with_counter(X: pd.DataFrame) -> pd.DataFrame:
    """Return a matrix with the day counter, its last column."""
    from xai_epf.columns import DAY_COUNTER
    from xai_epf.parameters import DEVELOPMENT

    counter = (pd.DatetimeIndex(X.index) - pd.Timestamp(DEVELOPMENT[0])).days
    return X.assign(**{DAY_COUNTER: counter.to_numpy()})
