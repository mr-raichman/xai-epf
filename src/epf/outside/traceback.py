"""How a failure is told as text: its traceback."""


def told(error: BaseException) -> str:
    """Return the traceback of the exception `error` as text."""
    import traceback

    return "".join(traceback.format_exception(error))
