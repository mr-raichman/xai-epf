"""The partition of a seed over the matrices of an information set."""

import datetime as dt
from collections.abc import Collection

from xai_epf.run.shared.split import Partition


def partition(seed: int, deleted: Collection[dt.date], gap: int) -> Partition:
    """Return the partition of a seed over the period, as `split.split`.

    Without the days `deleted` of some matrices, and with the gap of their information
    set, `gap`.
    """
    from xai_epf.parameters import DEVELOPMENT
    from xai_epf.run.shared import split

    return split.split(seed, DEVELOPMENT, deleted, gap)
