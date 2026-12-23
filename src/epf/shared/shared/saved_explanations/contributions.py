"""The contributions a fitted model saved, as one table of a row each day and hour."""


def contributions(model):
    """Return the contributions of a fitted model, `(rows, columns)`.

    Those of the network, `(days, columns, 24)`, with a row per day and hour.
    """
    values = model["values"]
    if values.ndim == 2:
        return values
    return values.transpose(0, 2, 1).reshape(-1, values.shape[1])
