"""How a library's own warnings are silenced: the warnings filter, for a block."""

import warnings


def ignored(*messages):
    """Return what silences, within the `with` that holds it, some warnings.

    Each of `messages` is the start of the text of a `UserWarning`, as a regular
    expression. The filters leave with the block.
    """
    return _Ignored(messages)


class _Ignored:
    """The filters of some `UserWarning`s, in force within a `with` and no longer."""

    def __init__(self, messages):
        """Keep the `messages` to ignore, each the start of a warning's text."""
        self._messages = messages
        self._kept = warnings.catch_warnings()

    def __enter__(self):
        """Put each filter in force."""
        self._kept.__enter__()
        for message in self._messages:
            warnings.filterwarnings("ignore", message, UserWarning)

    def __exit__(self, *failure):
        """Put the filters back as they were."""
        return self._kept.__exit__(*failure)
