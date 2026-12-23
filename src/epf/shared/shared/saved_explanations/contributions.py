"""The contributions a fitted model saved, as one table of a row each day and hour."""


def contributions(model):
    """Return the contributions of a fitted model, `(rows, columns)`, in `float64`.

    Those of the network, `(days, columns, 24)`, with a row per day and hour.
    """
    import numpy as np

    values = model["values"]
    table = np.moveaxis(values, 1, -1).reshape(-1, values.shape[1])
    return np.asarray(table, dtype=np.float64)
