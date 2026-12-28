"""How ESIOS is asked: its address, the person's key, and a query."""

import datetime as dt
from collections.abc import Sequence
from pathlib import Path

import requests

from xai_epf import Refusal
from xai_epf.door import Door

_URL = "https://api.esios.ree.es/indicators/"
_ACCEPT = "application/json; application/vnd.esios-api-v1+json"

# Seconds that a request waits for the answer of the service.
_TIMEOUT = 600

# What the line of the key opens with, in the file of the keys.
_KEY = "ESIOS_KEY"


def key(door: Door) -> str:
    from xai_epf import paths, unreadable

    file = paths.relative(paths.KEYS)
    if not door.exists(paths.KEYS):
        raise Refusal(f"{file} does not exist; create it with the line {_KEY}=<key>")
    mend = f"write it again as UTF-8 text, with the line {_KEY}=<key>"
    with unreadable.refused(paths.KEYS, mend):
        lines = door.read_text(paths.KEYS).splitlines()
    for line in lines:
        name, _, value = line.partition("=")
        if name.strip() == _KEY and value.strip():
            return value.strip()
    raise Refusal(f"{file} has no line {_KEY}=<key>")


def fetched(
    door: Door,
    key: str,
    indicator: int,
    aggregation: str,
    queries: Sequence[tuple[dt.date, dt.date, Path]],
) -> list[tuple[Path, int]]:
    """Keep the answer to each query, as it arrives, and return those it did not answer.

    `aggregation` is how each hour is given, `average` or `sum`. A query is `(first,
    last, path)`: the dates, both included, and the file where the answer is kept. The
    result lists, of each that is no answer of an indicator, its `path` and the HTTP
    status, in order. ESIOS out of reach is a refusal, what was kept before it there.
    """
    from xai_epf.dataset.esios.answer import is_answer

    refused = []
    with requests.Session() as session:
        session.headers.update({"x-api-key": key, "Accept": _ACCEPT})
        for first, last, path in queries:
            response = _response(session, indicator, aggregation, first, last)
            content = response.text.encode()
            if response.status_code == requests.codes.ok and is_answer(content):
                door.write(path, content)
            else:
                refused.append((path, response.status_code))
    return refused


def _response(
    session: requests.Session,
    indicator: int,
    aggregation: str,
    first: dt.date,
    last: dt.date,
) -> requests.Response:
    from xai_epf.commands import DATASET, DOWNLOAD, typed

    try:
        return session.get(
            _URL + str(indicator),
            timeout=_TIMEOUT,
            # ESIOS reads the dates in local time.
            params={
                "start_date": f"{first}T00:00",
                "end_date": f"{last}T23:59",
                "time_trunc": "hour",
                "time_agg": aggregation,
            },
        )
    except requests.exceptions.SSLError:
        why = "no secure connection could be made"
    except requests.Timeout:
        why = f"it did not answer in {_TIMEOUT} s"
    except (requests.ConnectionError, requests.exceptions.ChunkedEncodingError):
        why = "there is no connection, or it was dropped"
    raise Refusal(
        f"could not reach ESIOS: {why}; check the network and type "
        f'"{typed(DATASET, DOWNLOAD)}" again, which downloads only what is missing'
    )
