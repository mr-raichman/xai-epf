"""What an answer of ESIOS holds: an indicator's values, as JSON."""

from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    import pandas as pd


class Published(NamedTuple):
    """`instant` is as ESIOS writes it, and `value` is NaN where it writes a `null`."""

    geography: str
    instant: str
    value: float


def is_answer(content: bytes) -> bool:
    try:
        published(content)
    except ValueError:
        return False
    return True


def published(content: bytes) -> list[Published]:
    """Raise a `ValueError` where it holds no indicator, or no JSON."""
    import json
    import math

    # `datetime` and not `datetime_utc`, which mislabels the first 02:00 of the clock
    # change of October.
    try:
        return [
            Published(
                value["geo_name"],
                value["datetime"],
                math.nan if value["value"] is None else value["value"],
            )
            for value in json.loads(content)["indicator"]["values"]
        ]
    except (KeyError, TypeError) as error:
        raise ValueError("no indicator") from error


def instants(values: list[Published]) -> "pd.DatetimeIndex":
    import pandas as pd

    return pd.to_datetime(
        [value.instant for value in values], format="ISO8601", utc=True
    )
