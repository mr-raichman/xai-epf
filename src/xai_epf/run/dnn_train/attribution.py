"""The network's attribution of the rows explained, DeepExplainer's."""

from typing import NamedTuple

import numpy as np
import pandas as pd


class NetworkAttribution(NamedTuple):
    """The attribution of each hour's prediction, in EUR/MWh.

    `inputs` are the explained inputs, a column for each one of `columns`; `values`, the
    contributions, `(rows, columns, 24)`; and `base` is `(24,)`.
    """

    columns: list[str]
    inputs: np.ndarray
    values: np.ndarray
    base: np.ndarray


def explained(
    X: pd.DataFrame, found: tuple[np.ndarray, np.ndarray]
) -> NetworkAttribution:
    """Return the network's attribution of the rows of `X`.

    `found` is what `network.fit_rows` returns of the attribution: the contributions and
    the base, against the mean prediction of the background rows. As the network does
    not scale what it predicts, the attribution comes out already in EUR/MWh.
    """
    from xai_epf.run.shared.dnn.inputs import inputs

    shown = inputs(X)
    values, base = found
    return NetworkAttribution(list(shown.columns), shown.to_numpy(), values, base)
