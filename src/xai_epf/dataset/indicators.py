"""Each indicator in days by hours, read from its files and filled by its anchor."""

import datetime as dt
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from xai_epf import Refusal
from xai_epf.dataset.contents import Indicator
from xai_epf.dataset.esios import files
from xai_epf.dataset.esios.answer import Published
from xai_epf.system import System


def read(
    system: System,
    asked: dict[str, Indicator],
    span: tuple[dt.date, dt.date],
    *,
    downloaded: bool,
) -> tuple[dict[str, pd.DataFrame], dict[Path, str]]:
    """Look for no file where `downloaded`: a download has just left every one there.

    An anchor stands in `asked` before the indicators anchored to it.
    """
    from xai_epf.dataset.esios.answer import instants
    from xai_epf.dataset.esios.hourly import hourly
    from xai_epf.files import paths

    anchors = {indicator.anchor for indicator in asked.values()} - {None}
    anchored, frames, digests = {}, {}, {}
    for name, indicator in asked.items():
        folder = paths.DOWNLOADS / name
        of_years = files.files(folder, span)
        if not downloaded:
            files.refuse_absent(system, folder, of_years)
        found, of_files = _published(system, of_years.values())
        digests |= of_files
        try:
            values = _admissible(found, indicator.geography, only=indicator.only)
            if name in anchors:
                anchored[name] = set(instants(values))
            frame = hourly(
                values, anchored[indicator.anchor] if indicator.anchor else None
            )
            frames[name] = _within(frame, span)
        except Refusal as refusal:
            raise Refusal(f"the indicator {name} has {refusal}") from None
    return frames, digests


def _published(
    system: System, downloaded: Iterable[Path]
) -> tuple[list[Published], dict[Path, str]]:
    from xai_epf.utils.fingerprint import fingerprint

    found, digests = [], {}
    for path in downloaded:
        content = files.content(system, path)
        found += files.values(path, content)
        digests[path] = fingerprint([content])
    return found, digests


def _admissible(
    found: list[Published], geography: str, *, only: bool
) -> list[Published]:
    """Another geography beside an `only` one: ESIOS serves it no longer as declared.

    What would be chosen of it could be another thing with the same name.
    """
    if only:
        others = {value.geography for value in found} - {geography}
        if others:
            raise Refusal(
                f"other geographies besides {geography}: {', '.join(sorted(others))}"
            )
    values = [value for value in found if value.geography == geography]
    if not values:
        raise Refusal("no value")
    return values


def _within(frame: pd.DataFrame, span: tuple[dt.date, dt.date]) -> pd.DataFrame:
    first, last = span
    found = frame.loc[pd.Timestamp(first) : pd.Timestamp(last)]
    # Its files, of whole years, can hold only days beside the span.
    if found.empty:
        raise Refusal(f"no value from {first} to {last}")
    return found
