"""The value of a group against its contribution, at the hour of each row."""


def pairs(model, values, name):
    """Return the value of the group `name` and its contribution at each row's hour."""
    import numpy as np

    from epf.shared.calendar.hour_columns import HOUR_COLUMNS
    from epf.shared.shared.saved_explanations.group_members import members

    inputs = model["inputs"]
    found = members(model, name)
    if len(found) == 1:
        return inputs[:, found[0]], values[:, found[0]]
    # The network: at the row of day d and hour h, the column of hour h.
    x = inputs[:, found]
    y = values.reshape(len(inputs), len(HOUR_COLUMNS), -1)[
        :, np.arange(len(found)), found
    ]
    return x.ravel(), y.ravel()
