"""The format the records and the parameters are kept in: JSON files and bytes."""

import json
from pathlib import Path

from epf.door import Door


def read(door: Door, path: Path):
    """Return what the JSON file at `path`, in UTF-8, holds: dicts, lists and values."""
    return json.loads(door.read_text(path))


def decoded(content: bytes):
    """Return what the content of a JSON file, in UTF-8, says, as `read` does."""
    return json.loads(content)


def write(door: Door, path: Path, content) -> None:
    """Write the record `content` to JSON, whole or not at all."""
    from epf.shared import writable

    door.write(path, json.dumps(writable.plain(content), indent=2) + "\n")


def encoded(value):
    """Return the bytes JSON writes `value` as: what a fingerprint is made of."""
    return json.dumps(value).encode()
