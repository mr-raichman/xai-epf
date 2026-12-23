"""The line of a group's contribution against its value, with its slope per GW."""


def line(model, values, name):
    """Torna el pendent per GW i l'ordenada de la recta de la contribució de `name`."""
    import numpy as np

    from epf.shared.shared.saved_explanations.contribution_pairs import pairs
    from epf.shared.shared.per_gw import PER_GW

    x, y = (np.asarray(one, dtype=np.float64) for one in pairs(model, values, name))
    # En `float64`: amb els `float32` desats, `polyfit` ajusta en `float32`.
    slope, intercept = np.polyfit(x / PER_GW, y, 1)
    return float(slope), float(intercept)
