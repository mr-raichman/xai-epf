"""The one number a pass holds of a measure, for a family and its keys."""


def number(frame, measure, family, **keys):
    """Return the value of the only row `rows` finds, and fail if it is not one."""
    from epf.shared.figures.measure_rows import rows

    return float(rows(frame, measure, family, **keys)["value"].item())
