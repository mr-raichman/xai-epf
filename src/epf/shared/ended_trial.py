"""What a search's study tells of a trial that ended."""

from typing import Any, NamedTuple


class EndedTrial(NamedTuple):
    """Its number, its score, none where it diverged, and what was kept of it."""

    number: int
    score: float | None
    attributes: dict[str, Any]
