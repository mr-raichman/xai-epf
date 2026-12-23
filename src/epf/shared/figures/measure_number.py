"""The one number a pass holds of a measure, for a family and its keys."""


def number(frame, measure, family, **keys):
    """Torna el valor de l'única fila que `rows` troba, i falla si no n'és una."""
    from epf.shared.figures.measure_rows import rows

    return float(rows(frame, measure, family, **keys)["value"].item())
