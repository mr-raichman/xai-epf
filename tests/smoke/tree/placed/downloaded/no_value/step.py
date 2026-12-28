"""The act."""

from pathlib import Path


def step(state: Path) -> None:
    from tests.smoke import held

    held.change_values(state, "coal_sched_8/*", lambda _: [])
