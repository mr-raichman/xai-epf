"""The act."""

from pathlib import Path


def step(state: Path) -> None:
    import shutil

    from tests.smoke import held

    floor = held.lean_pass(state) / "floor"
    shutil.copytree(floor, floor.with_name("naive_previous_day"))
