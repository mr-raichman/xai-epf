"""The act."""

from pathlib import Path


def step(state: Path) -> None:
    import os

    from tests.smoke import held

    last = "gas_sched_11/2026"
    held.change_values(state, last, lambda _: [])
    # 2026-01-02, before the year is over.
    os.utime(held.downloaded(state, last), (1767312000, 1767312000))
