"""The act."""

from pathlib import Path


def step(state: Path) -> None:
    from tests.smoke import held

    held.change_values(
        state, "wind_fcst_1777/2020", lambda values: values[:100] + values[101:]
    )
