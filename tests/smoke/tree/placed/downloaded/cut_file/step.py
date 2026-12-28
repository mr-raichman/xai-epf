"""The act."""

from pathlib import Path


def step(state: Path) -> None:
    from tests.smoke import held

    held.halve(held.downloaded(state, "price_600/2020"))
