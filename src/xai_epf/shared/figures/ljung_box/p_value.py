"""How a figure writes a p-value."""

# The smallest p-value a figure writes; a smaller one is written there `p < 0,001`.
_SMALLEST_P = 0.001


def p_value(value: float) -> str:
    """Return `p = 0,03`, or `p < 0,001` below `_SMALLEST_P`."""
    from xai_epf.shared.look.figure import catalan

    if value < _SMALLEST_P:
        return f"p < {catalan(str(_SMALLEST_P))}"
    return f"p = {catalan(f'{value:.2g}')}"
