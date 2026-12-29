"""What is missing of the indicators' files, downloaded."""

import datetime as dt
from pathlib import Path

from xai_epf.dataset.esios import service
from xai_epf.files import paths
from xai_epf.system import System
from xai_epf.terminal import stderr
from xai_epf.utils import wording


def download(system: System) -> None:
    """With nothing missing, no key is asked for; a file refused stops no other."""
    from xai_epf import Refusal
    from xai_epf.dataset.contents import contents
    from xai_epf.dataset.esios.files import missing

    span, _, indicators = contents()
    lacking = {
        name: missing(system, paths.DOWNLOADS / name, span) for name in indicators
    }
    if not any(lacking.values()):
        stderr.tell(
            f"The {len(indicators)} indicators are already downloaded from {span[0]} "
            f"to {span[1]}"
        )
        return
    key = service.key(system)
    stderr.tell("Downloading the data from ESIOS\n")
    refused = []
    for name, indicator in indicators.items():
        refused += _download_indicator(
            system, key, name, indicator.id, indicator.aggregation, lacking[name]
        )
    if refused:
        files = wording.with_first(
            len(refused), "file", "files", paths.relative(refused[0])
        )
        raise Refusal(f"could not download {files}")


def _download_indicator(
    system: System,
    key: str,
    name: str,
    number: int,
    aggregation: str,
    queries: list[tuple[dt.date, dt.date, Path]],
) -> list[Path]:
    """Return the files that could not be downloaded."""
    refused = service.fetch(system, key, number, aggregation, queries)
    for path, status in refused:
        why = "the answer has no indicator" if status is None else f"HTTP {status}"
        stderr.tell_error(f"could not download {paths.relative(path)}: {why}")
    files = wording.counted(
        len(queries) - len(refused), "file downloaded", "files downloaded"
    )
    stderr.tell(f"{name}: {files}")
    return [path for path, _ in refused]
