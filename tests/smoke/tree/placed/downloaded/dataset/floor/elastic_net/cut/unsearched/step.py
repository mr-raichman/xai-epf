"""The act."""

from pathlib import Path


def step(state: Path) -> None:
    import shutil

    shutil.rmtree(state / "output" / "lean" / "searches")
