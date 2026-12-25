"""The cursor's codes a text is rewritten in place by, and whether stderr obeys them."""

# Moves the cursor up n lines, and erases from the cursor to the end of the screen.
UP = "\x1b[{}A"
ERASE_BELOW = "\x1b[J"


def live() -> bool:
    """Say whether stderr is a terminal that acts on the cursor codes."""
    from xai_epf.outside import ctypes, os, sys

    if not sys.stderr_is_terminal():
        return False
    if not os.on_windows():
        return True
    return ctypes.enabled_codes()
