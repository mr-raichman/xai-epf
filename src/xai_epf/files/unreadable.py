"""What a person is told of a file that is there and cannot be read."""

from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def refused(path: Path, mend: str) -> Generator[None]:
    """`mend` is what the person can do where the block cannot read the file."""
    from xai_epf import Refusal
    from xai_epf.files import paths

    try:
        yield
    except OSError as error:
        why = error.strerror
    except ValueError:
        why = "it is cut short, or holds something else"
    else:
        return
    raise Refusal(f"{paths.relative(path)} cannot be read: {why}; {mend}")
