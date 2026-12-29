"""How a record is written: JSON, of plain values."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from xai_epf.system import System


def read(
    system: System, path: Path, kept: Mapping[str, type], mend: str
) -> dict[str, Any]:
    """`kept` is the type of each value the record is of no use without.

    `mend` is what the person can do about one that cannot be read.
    """
    from xai_epf.files import unreadable

    with unreadable.refused(path, mend):
        record = json.loads(system.read_text(path))
        if not isinstance(record, dict) or not all(
            isinstance(record.get(name), kind) for name, kind in kept.items()
        ):
            raise ValueError("another record")
    return record


def write(system: System, path: Path, record: dict[str, Any]) -> None:
    system.write(path, json.dumps(plain(record), indent=2) + "\n")


def encoded(value: object) -> bytes:
    """Fingerprints kept on disk are of these bytes: spelt otherwise, none matches."""
    return json.dumps(value).encode()


def plain(value: object) -> object:
    """Return the value as JSON gives it back once written.

    What else JSON lacks is left to fail in the writing, instead of going in as a text
    that does not say so.
    """
    import datetime as dt

    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(item) for item in value]
    if isinstance(value, dt.date):
        return str(value)
    return value
