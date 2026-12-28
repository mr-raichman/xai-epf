"""The process that tries an elastic net dies, as one the system kills."""

import multiprocessing
from unittest import mock

if multiprocessing.current_process().name != "MainProcess":
    from sklearn.linear_model import ElasticNet

    def _fit(*_: object) -> None:
        import os

        os._exit(9)

    mock.patch.object(ElasticNet, "fit", _fit).start()
