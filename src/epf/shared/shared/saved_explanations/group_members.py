"""Where the columns of a group stand in a fitted model, in the order of their hours."""


def members(model, name):
    """Torna les posicions de les columnes del grup `name` en un model ajustat.

    Les troba pel grup que la passada hi va desar: una a la matriu per hora, la de
    l'hora de la fila, i les 24 de la diària en ordre d'hora.
    """
    import numpy as np

    from epf.shared.calendar.hour_columns import HOUR_COLUMNS

    members = np.flatnonzero(model["groups"] == name)
    if len(members) == 1:
        return members
    hour = {column: number for number, column in enumerate(HOUR_COLUMNS)}
    return np.array(
        sorted(members, key=lambda j: hour[str(model["columns"][j]).rsplit("_", 1)[1]])
    )
