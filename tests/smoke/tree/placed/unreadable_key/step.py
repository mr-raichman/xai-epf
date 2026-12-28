"""The act."""

from pathlib import Path


def step(state: Path) -> None:
    (state / "api-keys").write_text("ESIOS_KEY=a-key-of-the-smoke\n", encoding="utf-16")
