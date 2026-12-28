"""The act."""

from pathlib import Path


def step(state: Path) -> None:
    from tests.smoke import held

    # That of 03:00.
    held.set_price(state, slice(3, None, 24), "10.0")
