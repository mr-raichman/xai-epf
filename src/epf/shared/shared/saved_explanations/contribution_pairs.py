"""The value of a group against its contribution, at the hour of each row."""


def pairs(model, values, name):
    """Torna el valor del grup `name` i la seva contribució a l'hora de cada fila."""
    import numpy as np

    from epf.shared.shared.saved_explanations.group_members import members
    from epf.shared.calendar.hour_columns import HOUR_COLUMNS

    inputs = model["inputs"]
    found = members(model, name)
    if len(found) == 1:
        return inputs[:, found[0]], values[:, found[0]]
    # La xarxa neuronal: a la fila del dia d i l'hora h, la columna de l'hora h.
    x = inputs[:, found]
    y = values.reshape(len(inputs), len(HOUR_COLUMNS), -1)[
        :, np.arange(len(found)), found
    ]
    return x.ravel(), y.ravel()
