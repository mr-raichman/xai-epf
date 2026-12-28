"""The words typed at a terminal, and what is answered there."""

from pathlib import Path


def step(_: Path) -> str:
    from tests.smoke import terminal

    return terminal.watched(
        "xai-epf pass --set WITH_PRICE --lean --family floor",
        "n",
        "y",
        below="Continuing pass",
        columns=24,
    )
