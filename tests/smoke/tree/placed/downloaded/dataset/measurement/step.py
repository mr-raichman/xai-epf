"""The words typed at a terminal, and when they are stopped."""

from pathlib import Path


def step(_: Path) -> str:
    from tests.smoke import terminal

    return terminal.typed("xai-epf pass --set WITH_PRICE --family floor", until="·")
