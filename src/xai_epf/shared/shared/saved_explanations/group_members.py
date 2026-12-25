"""Where the columns of a group stand in a fitted model, in the order of their hours."""

from collections.abc import Mapping

import numpy as np


def members(model: Mapping[str, np.ndarray], name: str) -> np.ndarray:
    """Return the positions of the columns of the group `name` in a fitted model.

    It finds them by the group the pass saved in it: one in the hourly matrix, that of
    the row's hour, and the 24 of the daily one in order of hour.
    """
    from xai_epf.shared.calendar.hour_columns import HOUR_COLUMNS

    members = np.flatnonzero(model["groups"] == name)
    if len(members) == 1:
        return members
    hour = {column: number for number, column in enumerate(HOUR_COLUMNS)}
    return np.array(
        sorted(members, key=lambda j: hour[str(model["columns"][j]).rsplit("_", 1)[1]])
    )
