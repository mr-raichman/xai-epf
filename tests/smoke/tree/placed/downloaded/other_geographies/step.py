"""The act."""

from pathlib import Path


def step(state: Path) -> None:
    from tests.smoke import held

    held.change_values(
        state,
        "demand_fcst_1775/2020",
        lambda values: [
            values[0] | {"geo_name": "Canarias"},
            values[1] | {"geo_name": "Baleares"},
            *values[2:],
        ],
    )
