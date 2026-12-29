"""How ESIOS is asked: its address, the person's key, and a query."""

import datetime as dt
from collections.abc import Sequence
from pathlib import Path

import requests

from xai_epf import Refusal
from xai_epf.system import System

_URL = "https://api.esios.ree.es/indicators/"
_ACCEPT = "application/json; application/vnd.esios-api-v1+json"

# In seconds.
_TIMEOUT = 600

_KEY = "ESIOS_KEY"


def key(system: System) -> str:
    from xai_epf.files import paths, unreadable

    file = paths.relative(paths.KEYS)
    if not system.exists(paths.KEYS):
        raise Refusal(f"{file} does not exist; create it with the line {_KEY}=<key>")
    mend = f"delete it and create it again, in UTF-8, with the line {_KEY}=<key>"
    with unreadable.refused(paths.KEYS, mend):
        lines = system.read_text(paths.KEYS).splitlines()
    for line in lines:
        name, _, value = line.partition("=")
        if name.strip() == _KEY and value.strip():
            return value.strip()
    raise Refusal(f"{file} has no line {_KEY}=<key>")


def fetch(
    system: System,
    key: str,
    indicator: int,
    aggregation: str,
    queries: Sequence[tuple[dt.date, dt.date, Path]],
) -> list[tuple[Path, int | None]]:
    """Return the path of each query answered with no indicator, and the HTTP status.

    The status is `None` where ESIOS answered well, but with no indicator. `aggregation`
    is `average` or `sum`, and the two dates of a query are included.
    """
    from xai_epf.dataset.esios.answer import is_answer

    refused: list[tuple[Path, int | None]] = []
    with requests.Session() as session:
        session.headers.update({"x-api-key": key, "Accept": _ACCEPT})
        for first, last, path in queries:
            response = _response(session, indicator, aggregation, first, last)
            content = response.text.encode()
            if response.status_code != requests.codes.ok:
                refused.append((path, response.status_code))
            elif is_answer(content):
                system.write(path, content)
            else:
                refused.append((path, None))
    return refused


def _response(
    session: requests.Session,
    indicator: int,
    aggregation: str,
    first: dt.date,
    last: dt.date,
) -> requests.Response:
    from xai_epf.terminal.commands import DATASET, DOWNLOAD, typed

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
