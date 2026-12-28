"""The act."""

from pathlib import Path


def step(state: Path) -> None:
    from tests.smoke import held

    held.set_price(state, slice(2000, 2001), "50.0")
