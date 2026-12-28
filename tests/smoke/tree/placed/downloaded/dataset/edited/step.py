"""The act."""

from pathlib import Path


def step(state: Path) -> None:
    from tests.smoke import held

    held.lengthen(state / "data" / "dataset.csv")
