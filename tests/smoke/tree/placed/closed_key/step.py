"""The act."""

from pathlib import Path


def step(state: Path) -> None:
    keys = state / "api-keys"
    keys.write_text("ESIOS_KEY=a-key-of-the-smoke\n", encoding="utf-8")
    keys.chmod(0)
