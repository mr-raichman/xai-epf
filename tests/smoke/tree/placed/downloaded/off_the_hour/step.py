"""The act."""

from pathlib import Path
from typing import Any


def step(state: Path) -> None:
    from tests.smoke import held

    held.change_values(state, "wind_fcst_1777/2020", _moved)


def _moved(values: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the values, one a quarter of an hour later."""
    one = values[100]
    later = one | {"datetime": one["datetime"].replace(":00:00", ":15:00")}
    return [*values[:100], later, *values[101:]]
