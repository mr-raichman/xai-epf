"""The act."""

from pathlib import Path


def step(state: Path) -> None:
    from tests.smoke import held

    held.set_price(state, slice(1000, 1001), "50.0")
