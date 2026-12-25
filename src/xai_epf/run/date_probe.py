"""The date probe, the tree with a day counter.

It is a family of its own, fitted on the hourly matrix with the counter added. With a
shuffled partition, a held-out week lies between training weeks, and a model that knows
how to place a row in time can interpolate the period's level instead of reading it from
the input, the reason why Trebbien et al. (2023) take the CO2 out of it: the share of
the attribution the counter takes, and what it takes off the error, say how much it does
so. It is fitted with the best configuration of each seed of the tree's search, so that
only the counter sets it apart from the tree it is compared with.
"""

from typing import Any

import numpy as np
import pandas as pd

from xai_epf.run import lightgbm_name
from xai_epf.run.lightgbm_plan import FAMILIES as TREE

# Name of the family.
_NAME = "date_probe"

# The column of the date probe's counter, the days since the first of the period.
_DAY_COUNTER = "day_counter"

# The family, as a pass plans it: the tree's numbers, and the best configuration of each
# seed of the tree's search; the column of its counter; and that, unlike the tree, it is
# not interpreted.
FAMILIES: dict[str, dict[str, Any]] = {
    _NAME: TREE[lightgbm_name.NAME]
    | {
        "kept": 1,
        "searched_as": lightgbm_name.NAME,
        "counter": _DAY_COUNTER,
        "interpreted": False,
    }
}


def with_counter(
    X: pd.DataFrame, groups: np.ndarray
) -> tuple[pd.DataFrame, np.ndarray]:
    """Return a matrix `X` with the day counter, and `groups` with the counter's.

    `groups` are those of the columns of `X`, and the counter is the last one.
    """
    from xai_epf.parameters import DEVELOPMENT
    from xai_epf.shared.groups.seriesless_groups import DATE

    counter = (pd.DatetimeIndex(X.index) - pd.Timestamp(DEVELOPMENT[0])).days
    return X.assign(**{_DAY_COUNTER: counter.to_numpy()}), np.append(groups, DATE)
