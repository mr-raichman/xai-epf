"""The words typed at a terminal, with a stand-in."""

from pathlib import Path


def step(_: Path) -> str:
    from tests.smoke import terminal

    return terminal.typed(
        "xai-epf pass --set WITH_PRICE --lean --family floor --continue",
        environment={"STAND_IN": str(terminal.STAND_INS / "no_number.py")},
    )
