"""The line of a group's contribution against its value, with its slope per GW."""


def line(model, values, name):
    """Return the slope per GW and the intercept of `name`'s contribution line."""
    import numpy as np

    from epf.shared.shared.saved_explanations.contribution_pairs import pairs
    from epf.shared.shared.per_gw import PER_GW

    x, y = (np.asarray(one, dtype=np.float64) for one in pairs(model, values, name))
    # In `float64`: with the saved `float32`, `polyfit` fits in `float32`.
    slope, intercept = np.polyfit(x / PER_GW, y, 1)
    return float(slope), float(intercept)
