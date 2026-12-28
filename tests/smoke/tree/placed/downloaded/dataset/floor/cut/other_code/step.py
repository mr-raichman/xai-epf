"""The act."""

from pathlib import Path


def step(state: Path) -> None:
    (state / "src" / "xai_epf" / "more.py").touch()
