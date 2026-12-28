"""What the machine says of itself: its load, and that it ran out of memory or disk."""


def load() -> tuple[float, float, float] | None:
    """Return the three load averages, or `None` on Windows, which gives none."""
    import os

    return os.getloadavg() if hasattr(os, "getloadavg") else None


def exhausted(error: BaseException) -> str | None:
    """Return what the machine ran out of as it raised `error`, or `None` if nothing.

    It is told as a refusal says it, with what the error says of itself.
    """
    import errno

    if isinstance(error, MemoryError):
        told = "the machine ran out of memory"
    # A disk is full for all, or for one whose share of it is used up.
    elif isinstance(error, OSError) and error.errno in (errno.ENOSPC, errno.EDQUOT):
        told = "the disk ran out of space"
    else:
        return None
    return f"{told}: {error}" if str(error) else told
