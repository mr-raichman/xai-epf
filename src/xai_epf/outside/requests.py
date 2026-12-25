"""How the data is asked of the web service: ESIOS, the API of Red Eléctrica, by HTTP.

The service answers each query with a file of values, which this module keeps whole
where it is told. What it hands up is the answers it was refused.
"""

import datetime as dt
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from xai_epf.door import Door

if TYPE_CHECKING:
    import requests

_URL = "https://api.esios.ree.es/indicators/"
_ACCEPT = "application/json; application/vnd.esios-api-v1+json"

# Seconds that a request waits for the answer of the service.
_TIMEOUT = 600


def fetched(
    door: Door,
    key: str,
    indicator: int,
    aggregation: str,
    queries: Sequence[tuple[dt.date, dt.date, Path]],
) -> list[tuple[Path, int]]:
    """Keep the service's answer to each query, and return those it did not answer.

    `key` is the person's key of the service, `indicator` the number of what is asked
    and `aggregation` how the service gives each hour, `average` or `sum`. A query is
    `(first, last, path)`, the dates from `first` to `last`, both included and read
    in local time, and the file where the answer is kept, as it arrives. An answer
    that is not the indicator's values is not kept: the result lists, of each, its
    `path` and the HTTP status, in order.
    """
    import requests

    refused = []
    with requests.Session() as session:
        session.headers.update({"x-api-key": key, "Accept": _ACCEPT})
        for first, last, path in queries:
            response = session.get(
                _URL + str(indicator),
                timeout=_TIMEOUT,
                params={
                    "start_date": f"{first}T00:00",
                    "end_date": f"{last}T23:59",
                    "time_trunc": "hour",
                    "time_agg": aggregation,
                },
            )
            if (
                response.status_code != requests.codes.ok
                or "indicator" not in _json_or_empty(response)
            ):
                refused.append((path, response.status_code))
                continue
            door.write(path, response.text)
    return refused


def _json_or_empty(response: "requests.Response") -> dict[str, Any]:
    """Return what the answer holds as JSON, or an empty dict where it is not JSON."""
    try:
        return response.json()
    except ValueError:
        return {}
