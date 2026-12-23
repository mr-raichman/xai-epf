"""How a message counts things: `1 trial`, `3 trials`, and which is the first."""


def counted(count, one, many):
    """Return `1 trial` or `3 trials`, from `one` and `many`, singular and plural."""
    return f"1 {one}" if count == 1 else f"{count} {many}"


def with_first(count, one, many, first):
    """Return `1 file, 2019.json` or `3 files, the first 2019.json`, as `counted`."""
    which = first if count == 1 else f"the first {first}"
    return f"{counted(count, one, many)}, {which}"
