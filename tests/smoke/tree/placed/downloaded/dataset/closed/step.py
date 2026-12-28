"""The act."""

from pathlib import Path


def step(state: Path) -> None:
    (state / "data" / "dataset.csv").chmod(0)
