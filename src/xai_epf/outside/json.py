"""The format the records and the parameters are kept in: JSON files and bytes."""

import json
from pathlib import Path
from typing import Any

from xai_epf.door import Door


def read(door: Door, path: Path) -> dict[str, Any]:
    """Return what the JSON file at `path`, in UTF-8, holds: dicts, lists and values."""
    return json.loads(door.read_text(path))


def decoded(content: bytes) -> dict[str, Any]:
    """Return what the content of a JSON file, in UTF-8, says, as `read` does."""
    return json.loads(content)


def write(door: Door, path: Path, content: dict[str, Any]) -> None:
    """Write the record `content` to JSON, whole or not at all."""
    from xai_epf.shared import writable

    door.write(path, json.dumps(writable.plain(content), indent=2) + "\n")


def encoded(value: object) -> bytes:
    """Return the bytes JSON writes `value` as: what a fingerprint is made of."""
    return json.dumps(value).encode()
