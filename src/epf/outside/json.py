"""The format the records and the parameters are kept in: JSON files and bytes."""

import json


def read(path):
    """Return what the JSON file at `path` holds, in UTF-8: its dicts, lists and values."""
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, content):
    """Escriu el registre `content` a JSON, sencer o gens."""
    from epf import paths
    from epf.contract import writable

    path.parent.mkdir(parents=True, exist_ok=True)
    paths.write_whole(path, json.dumps(writable.plain(content), indent=2) + "\n")


def encoded(value):
    """Return the bytes JSON writes `value` as: what a fingerprint is made of."""
    return json.dumps(value).encode()
