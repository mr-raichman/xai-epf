"""How a figure writes a p-value."""

# El valor p més petit que una figura escriu; un de menor s'hi escriu `p < 0,001`.
_SMALLEST_P = 0.001


def p_value(value):
    """Torna `p = 0,03`, o `p < 0,001` per sota de `_SMALLEST_P`."""
    from epf.shared.look.figure import catalan

    if value < _SMALLEST_P:
        return f"p < {catalan(str(_SMALLEST_P))}"
    return f"p = {catalan(f'{value:.2g}')}"
