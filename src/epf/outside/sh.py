"""The shell's syntax, which the words of a program typed in a line are split by."""

import shlex


def words(line):
    """Return the words of `line` as a shell splits them."""
    return shlex.split(line)
