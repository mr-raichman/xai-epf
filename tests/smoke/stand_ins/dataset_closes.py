"""The dataset is closed to the person as a pass starts its first process."""

from multiprocessing.context import SpawnProcess
from unittest import mock

_REAL = SpawnProcess.start


def _start(process: SpawnProcess) -> None:
    from xai_epf.files import paths

    (paths.DATA / "dataset.csv").chmod(0)
    _REAL(process)


mock.patch.object(SpawnProcess, "start", _start).start()
