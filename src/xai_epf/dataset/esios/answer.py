"""What an answer of ESIOS holds: an indicator's values, as JSON."""

from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    import pandas as pd


class Published(NamedTuple):
    """A value of an indicator, its instant as ESIOS writes it."""

    geography: str
    instant: str
    value: float


def is_answer(content: bytes) -> bool:
    """Say whether what ESIOS sent holds an indicator."""
    try:
        published(content)
    except ValueError:
        return False
    return True


def published(content: bytes) -> list[Published]:
    """Return the values of an answer; a `ValueError` where it holds no indicator."""
    import json

    # `datetime` and not `datetime_utc`, which mislabels the first 02:00 of the clock
    # change of October.
    try:
        return [
            Published(value["geo_name"], value["datetime"], value["value"])
            for value in json.loads(content)["indicator"]["values"]
        ]
    except (KeyError, TypeError) as error:
        raise ValueError("no indicator") from error


def instants(values: list[Published]) -> "pd.DatetimeIndex":
    """Return the instant of each value, in UTC."""
    import pandas as pd

    return pd.to_datetime(
        [value.instant for value in values], format="ISO8601", utc=True
    )
