"""The contributions a fitted model saved, as one table of a row each day and hour."""


def contributions(model):
    """Torna les contribucions d'un model ajustat, `(files, columnes)`.

    Les de la xarxa neuronal, `(dies, columnes, 24)`, amb una fila per dia i hora.
    """
    values = model["values"]
    if values.ndim == 2:
        return values
    return values.transpose(0, 2, 1).reshape(-1, values.shape[1])
