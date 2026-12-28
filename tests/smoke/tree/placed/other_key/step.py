"""The act."""

from pathlib import Path


def step(state: Path) -> None:
    (state / "api-keys").write_text("AEMET_KEY=another\n", encoding="utf-8")
