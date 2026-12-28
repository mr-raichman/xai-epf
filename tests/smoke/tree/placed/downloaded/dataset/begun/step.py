"""The act."""

from pathlib import Path


def step(state: Path) -> None:
    from tests.smoke import held

    begun = held.lean_pass(state)
    begun.mkdir(parents=True)
    for name in ("daily", "hourly"):
        (begun / f"matrix_{name}.csv").touch()
