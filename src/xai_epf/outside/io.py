"""How what a library writes to a file is taken as bytes, with no file."""

from collections.abc import Callable
from typing import BinaryIO


def written(write: Callable[[BinaryIO], None]) -> bytes:
    """Return the bytes `write` writes to the open file it is called with."""
    import io

    file = io.BytesIO()
    write(file)
    return file.getvalue()
