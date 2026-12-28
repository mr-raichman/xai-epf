"""The act."""

from pathlib import Path


def step(state: Path) -> None:
    from tests.smoke import held

    held.change_values(
        state,
        "solar_fcst_1779/*",
        lambda values: (one | {"value": None} for one in values),
    )
