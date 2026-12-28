"""Each indicator in days by hours, read from its files and filled by its anchor."""

import datetime as dt
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from xai_epf import Refusal
from xai_epf.dataset.contents import Indicator
from xai_epf.dataset.esios import files
from xai_epf.dataset.esios.answer import Published
from xai_epf.door import Door


def read(
    door: Door,
    asked: dict[str, Indicator],
    span: tuple[dt.date, dt.date],
    *,
    downloaded: bool,
) -> tuple[dict[str, pd.DataFrame], dict[Path, str]]:
    """Read each indicator `asked`, by the name of its folder, on the days of `span`.

    An anchor must precede in `asked` the indicators anchored to it, and `downloaded`
    says that a download has just left every file there, which is else looked for. It
    also returns the digest of each file read.
    """
    from xai_epf import paths
    from xai_epf.dataset.esios.answer import instants
    from xai_epf.dataset.esios.hourly import hourly

    anchors = {indicator.anchor for indicator in asked.values()} - {None}
    anchored, frames, digests = {}, {}, {}
    for name, indicator in asked.items():
        folder = paths.DOWNLOADS / name
        of_years = files.files(folder, span)
        if not downloaded:
            files.refuse_absent(door, folder, of_years)
        found, of_files = _published(door, of_years.values())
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
    door: Door, downloaded: Iterable[Path]
) -> tuple[list[Published], dict[Path, str]]:
    """Return all that the downloaded files of an indicator hold, and their digests."""
    from xai_epf.fingerprint import fingerprint

    found, digests = [], {}
    for path in downloaded:
        content = files.content(door, path)
        found += files.values(path, content)
        digests[path] = fingerprint([content])
    return found, digests


def _admissible(
    found: list[Published], geography: str, *, only: bool
) -> list[Published]:
    """Return the values of the indicator's `geography`, and refuse it with none.

    With `only`, it refuses values that carry any other geography: it means that ESIOS
    no longer serves the indicator as declared, and what would be chosen of it could be
    another thing with the same name. Without `only`, it chooses the geography among
    those that the values carry, like those of the price, which carry six.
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
    """Return the days of an indicator within `span`, and refuse it with none.

    Its files, of whole years, can hold values of the days beside it alone.
    """
    first, last = span
    found = frame.loc[pd.Timestamp(first) : pd.Timestamp(last)]
    if found.empty:
        raise Refusal(f"no value from {first} to {last}")
    return found
