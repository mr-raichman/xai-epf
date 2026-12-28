"""The act."""

from pathlib import Path


def step(state: Path) -> None:
    from tests.smoke import held

    lost = {"2025-04-28T10", "2025-04-28T11"}
    held.change_values(
        state,
        "*_sched_*/2025",
        lambda values: (one for one in values if one["datetime"][:13] not in lost),
    )
