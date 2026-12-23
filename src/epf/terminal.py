"""The cursor's codes a text is rewritten in place by, and whether stderr obeys them."""

# Puja el cursor n línies, i esborra del cursor al final de la pantalla.
UP = "\x1b[{}A"
ERASE_BELOW = "\x1b[J"


def live():
    """Diu si stderr és un terminal que actua sobre els codis del cursor."""
    from epf.outside import ctypes, os, sys

    if not sys.stderr_is_terminal():
        return False
    if not os.on_windows():
        return True
    return ctypes.enabled_codes()
