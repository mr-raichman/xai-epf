"""How a record is written: JSON, of plain values."""

import json
from pathlib import Path
from typing import Any

from xai_epf.door import Door


def read(door: Door, path: Path) -> dict[str, Any]:
    return json.loads(door.read_text(path))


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
