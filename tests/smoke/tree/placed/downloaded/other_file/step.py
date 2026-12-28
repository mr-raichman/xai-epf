"""The act."""

from pathlib import Path


def step(state: Path) -> None:
    from tests.smoke import held

    file = held.downloaded(state, "price_600/2020")
    file.write_text('{"errors": []}', encoding="utf-8")
