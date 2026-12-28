"""What a person is told of a file that is there and cannot be read."""

from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def refused(path: Path, mend: str) -> Generator[None]:
    """Refuse the file of a path where the block, which reads it, cannot.

    An `OSError` says why; a `ValueError`, that what the file holds is not what it
    should. `mend` is what the person can do about it.
    """
    from xai_epf import Refusal, paths

    try:
        yield
    except OSError as error:
        why = error.strerror
    except ValueError:
        why = "it is cut short, or holds something else"
    else:
        return
    raise Refusal(f"{paths.relative(path)} cannot be read: {why}; {mend}")
