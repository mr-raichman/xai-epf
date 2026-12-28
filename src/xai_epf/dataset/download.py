"""What is missing of the indicators' files, downloaded."""

import datetime as dt
from pathlib import Path

from xai_epf import paths, terminal, wording
from xai_epf.dataset.esios import service
from xai_epf.door import Door


def download(door: Door) -> None:
    """With nothing missing, no key is asked for; a file refused stops no other."""
    from xai_epf import Refusal
    from xai_epf.dataset.contents import contents
    from xai_epf.dataset.esios.files import missing

    span, _, indicators = contents()
    lacking = {name: missing(door, paths.DOWNLOADS / name, span) for name in indicators}
    if not any(lacking.values()):
        terminal.tell(
            f"The {len(indicators)} indicators are already downloaded from {span[0]} "
            f"to {span[1]}"
        )
        return
    key = service.key(door)
    terminal.tell("Downloading the data from ESIOS\n")
    refused = []
    for name, indicator in indicators.items():
        refused += _refused(
            door, key, name, indicator.id, indicator.aggregation, lacking[name]
        )
    if refused:
        files = wording.with_first(
            len(refused), "file", "files", paths.relative(refused[0])
        )
        raise Refusal(f"could not download {files}")


def _refused(
    door: Door,
    key: str,
    name: str,
    number: int,
    aggregation: str,
    queries: list[tuple[dt.date, dt.date, Path]],
) -> list[Path]:
    """Download what `queries` ask, and tell and return the files that ESIOS refused."""
    refused = service.fetched(door, key, number, aggregation, queries)
    for path, status in refused:
        why = "the answer has no indicator" if status is None else f"HTTP {status}"
        terminal.tell_error(f"could not download {paths.relative(path)}: {why}")
    files = wording.counted(
        len(queries) - len(refused), "file downloaded", "files downloaded"
    )
    terminal.tell(f"{name}: {files}")
    return [path for path, _ in refused]
