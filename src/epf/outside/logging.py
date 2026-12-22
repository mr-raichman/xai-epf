"""How a library's own log lines are silenced: a filter on its logger, for a block."""


def dropped(name, start):
    """Return what drops, within the `with` that holds it, some lines of a logger.

    They are the lines of the logger `name` whose text starts with `start`; the filter
    leaves with the block.
    """
    return _Dropped(name, start)


class _Dropped:
    """The filter of the lines of a logger that start as said, while a `with` holds it."""

    def __init__(self, name, start):
        """Keep the logger `name` and the `start` of the lines that it drops."""
        import logging

        self._logger = logging.getLogger(name)
        self._start = start

    def _kept(self, record):
        """Say whether the record is none of those dropped."""
        return not record.getMessage().startswith(self._start)

    def __enter__(self):
        """Put the filter in force."""
        self._logger.addFilter(self._kept)

    def __exit__(self, *failure):
        """Take the filter out, a failure of the block among the cases."""
        self._logger.removeFilter(self._kept)
