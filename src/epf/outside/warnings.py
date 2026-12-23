"""How a library's own warnings are silenced: the warnings filter, for a block."""

import warnings
from contextlib import AbstractContextManager
from types import TracebackType


def ignored(*messages: str) -> AbstractContextManager[None]:
    """Return what silences, within the `with` that holds it, some warnings.

    Each of `messages` is the start of the text of a `UserWarning`, as a regular
    expression. The filters leave with the block.
    """
    return _Ignored(messages)


class _Ignored:
    """The filters of some `UserWarning`s, in force within a `with` and no longer."""

    def __init__(self, messages: tuple[str, ...]) -> None:
        """Keep the `messages` to ignore, each the start of a warning's text."""
        self._messages = messages
        self._kept = warnings.catch_warnings()

    def __enter__(self) -> None:
        """Put each filter in force."""
        self._kept.__enter__()
        for message in self._messages:
            warnings.filterwarnings("ignore", message, UserWarning)

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        """Put the filters back as they were."""
        self._kept.__exit__(kind, error, trace)
