"""How a record is written: JSON, of plain values."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from xai_epf.door import Door


def read(door: Door, path: Path, kept: Mapping[str, type], mend: str) -> dict[str, Any]:
    """Return a record, refused where it cannot be read, `mend` what to do about it.

    `kept` is the type of each value it is of no use without, by its name.
    """
    from xai_epf import unreadable

    with unreadable.refused(path, mend):
        record = json.loads(door.read_text(path))
        if not isinstance(record, dict) or not all(
            isinstance(record.get(name), kind) for name, kind in kept.items()
        ):
            raise ValueError("another record")
    return record


def write(door: Door, path: Path, record: dict[str, Any]) -> None:
    door.write(path, json.dumps(plain(record), indent=2) + "\n")


def encoded(value: object) -> bytes:
    """Return the bytes a fingerprint takes of a plain value."""
    return json.dumps(value).encode()


def plain(value: object) -> object:
    """Return a value as JSON gives it back once written.

    The dates, the tuples and the keys are converted; anything else that JSON lacks is
    left to fail in the writing, instead of going in as a text that does not say so.
    """
    import datetime as dt

    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(item) for item in value]
    if isinstance(value, dt.date):
        return str(value)
    return value
