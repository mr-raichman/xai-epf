"""How a failure is told as text: its traceback."""

import traceback


def told(error):
    """Return the traceback of the exception `error` as text."""
    return "".join(traceback.format_exception(error))
