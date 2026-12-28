"""The words every command says alike: a failure, a count, and which is the first."""

import datetime as dt


def error(text: str) -> str:
    return f"error: {text}"


def counted(count: int, one: str, many: str) -> str:
    """Return `1 trial` or `3 trials`, from `one` and `many`, singular and plural."""
    return f"1 {one}" if count == 1 else f"{count} {many}"


def with_first(count: int, one: str, many: str, first: str | int | dt.date) -> str:
    """Return `1 file, 2019.json` or `3 files, the first 2019.json`."""
    which = first if count == 1 else f"the first {first}"
    return f"{counted(count, one, many)}, {which}"
