"""The shell's syntax, which the words of a program typed in a line are split by."""


def words(line: str) -> list[str]:
    """Return the words of `line` as a shell splits them."""
    import shlex

    return shlex.split(line)
