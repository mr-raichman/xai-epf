"""How a library's own log lines are silenced: a filter on its logger, for a block."""

from contextlib import AbstractContextManager
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import logging


def dropped(name: str, start: str) -> AbstractContextManager[None]:
    """Return what drops, within the `with` that holds it, some lines of a logger.

    They are the lines of the logger `name` whose text starts with `start`; the filter
    leaves with the block.
    """
    return _Dropped(name, start)


class _Dropped:
    """The filter of a logger's lines that start as said, while a `with` holds it."""

    def __init__(self, name: str, start: str) -> None:
        """Keep the logger `name` and the `start` of the lines that it drops."""
        import logging

        self._logger = logging.getLogger(name)
        self._start = start

    def _kept(self, record: "logging.LogRecord") -> bool:
        """Say whether the record is none of those dropped."""
        return not record.getMessage().startswith(self._start)

    def __enter__(self) -> None:
        """Put the filter in force."""
        self._logger.addFilter(self._kept)

    def __exit__(self, *failure: object) -> None:
        """Take the filter out, a failure of the block among the cases."""
        self._logger.removeFilter(self._kept)
