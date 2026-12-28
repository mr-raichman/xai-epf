"""The act."""

from pathlib import Path


def step(state: Path) -> None:
    (state / "uv.lock").write_text("version = 2\n", encoding="utf-8")
