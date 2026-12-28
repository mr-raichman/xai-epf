"""The act."""

from pathlib import Path
from typing import Any


def step(state: Path) -> None:
    from tests.smoke import held

    held.change_values(state, "wind_fcst_1777/2020", _with_quarters)


def _with_quarters(values: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the values, and an hour's at each other of its quarters too."""
    hour = values[100]
    return values + [
        hour | {"datetime": hour["datetime"].replace(":00:00", f":{minute}:00")}
        for minute in (15, 30, 45)
    ]
