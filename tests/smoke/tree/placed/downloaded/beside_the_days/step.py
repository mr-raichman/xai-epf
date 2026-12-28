"""The act."""

from pathlib import Path


def step(state: Path) -> None:
    from tests.smoke import held

    held.change_values(
        state,
        "price_600/*",
        lambda values: (one for one in values if one["datetime"] < "2018-12-25"),
    )
