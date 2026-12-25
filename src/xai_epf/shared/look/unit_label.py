"""How the title of an axis carries its unit."""


def unit_label(label: str, unit: str) -> str:
    """Return an axis's title with its unit, `preu (EUR/MWh)`, or alone without one."""
    from xai_epf.shared.units import UNITLESS

    return label if unit == UNITLESS else f"{label} ({unit})"
