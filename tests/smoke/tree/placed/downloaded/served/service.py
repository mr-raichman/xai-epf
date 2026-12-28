"""requests as the smoke's download imports it: its own, which finds ESIOS here.

It stands in the state as `requests.py`, before the installed one on the path, and is
that one once imported. A server of this process answers at 127.0.0.1, by HTTP, what is
sent to ESIOS's address: an indicator's values, as `esios.py` makes them. The variable
`ESIOS`, where it is there, says how it does otherwise: a status, answered with no
indicator; `empty`, answered well and with none; `cut`, an answer dropped before its
end, but for the first; `silent`, no answer; `insecure`, a server with no secure
connection; or `away`, none there.
"""

import http.server
import os
import threading
from typing import TYPE_CHECKING
from unittest import mock

from urllib3 import Timeout

if TYPE_CHECKING:
    from requests import PreparedRequest
    from requests.adapters import HTTPAdapter
    from urllib3 import HTTPConnectionPool

_ESIOS = "https://api.esios.ree.es/"
_KEY = "a-key-of-the-smoke"
_UNAUTHORIZED = 401
_OTHERWISE = os.environ.get("ESIOS", "")


class _Service(http.server.BaseHTTPRequestHandler):
    answered = 0

    def do_GET(self) -> None:
        if _OTHERWISE == "silent":
            threading.Event().wait()
        status = int(_OTHERWISE) if _OTHERWISE.isdigit() else http.HTTPStatus.OK
        if self.headers["x-api-key"] != _KEY:
            status = _UNAUTHORIZED
        content = b"{}"
        if status == http.HTTPStatus.OK and _OTHERWISE != "empty":
            content = self._values()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        if _OTHERWISE == "cut" and _Service.answered:
            content = content[:-1]
            self.close_connection = True
        _Service.answered += 1
        self.wfile.write(content)

    def _values(self) -> bytes:
        import importlib
        import urllib.parse

        asked = urllib.parse.urlsplit(self.path)
        query = dict(urllib.parse.parse_qsl(asked.query))
        # It stands beside this file in the state.
        return importlib.import_module("esios").answer(
            int(asked.path.removeprefix("/indicators/")),
            query["start_date"].removesuffix("T00:00"),
            query["end_date"].removesuffix("T23:59"),
            query["time_agg"],
        )


class _Soon(Timeout):
    """A short wait, where the study waits ten minutes for an answer."""

    def __init__(self, **_: float) -> None:
        super().__init__(0.5)


def _serve() -> str:
    """Serve at a free port, for as long as the process lasts, and return where."""
    # It logs nothing: what the command prints is its own.
    mock.patch.object(_Service, "log_message").start()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Service)
    if _OTHERWISE == "away":
        server.server_close()
    else:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    scheme = "https" if _OTHERWISE == "insecure" else "http"
    return f"{scheme}://127.0.0.1:{server.server_port}/"


def _import_own() -> None:
    """Put the installed requests in this one's place, its ESIOS the one served."""
    import sys
    from pathlib import Path

    here = sys.path.index(str(Path(__file__).parent))
    beside = sys.path.pop(here)
    del sys.modules[__name__]
    from requests import adapters

    sys.path.insert(here, beside)
    mock.patch.object(
        adapters.HTTPAdapter, "get_connection_with_tls_context", _connected
    ).start()
    if _OTHERWISE == "silent":
        mock.patch.object(adapters, "TimeoutSauce", _Soon).start()


def _connected(
    adapter: "HTTPAdapter", request: "PreparedRequest", *_: object, **__: object
) -> "HTTPConnectionPool":
    """Return the connections to where ESIOS is served, for a request to it."""
    from requests import ConnectionError as NotReachedError

    if not str(request.url).startswith(_ESIOS):
        raise NotReachedError(f"{request.url} is not ESIOS's")
    return adapter.poolmanager.connection_from_url(_SERVED)


_SERVED = _serve()
_import_own()
