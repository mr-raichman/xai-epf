"""How the title of an axis carries its unit."""


def unit_label(label, unit):
    """Torna el títol d'un eix amb la unitat, `preu (EUR/MWh)`, o sol si no en té."""
    from epf.contract.explanation import UNITLESS

    return label if unit == UNITLESS else f"{label} ({unit})"
