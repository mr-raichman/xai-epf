"""The act."""

from pathlib import Path


def step(state: Path) -> None:
    from tests.smoke import held

    held.downloaded(state, "price_600/2021").chmod(0)
