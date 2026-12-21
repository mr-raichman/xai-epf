"""The format the records and the parameters are kept in: JSON files and bytes."""

import datetime
import json

from epf import paths


def read(path):
    """Return what the JSON file at `path` holds, in UTF-8: its dicts, lists and values."""
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, content):
    """Escriu el registre `content` a JSON, sencer o gens."""
    path.parent.mkdir(parents=True, exist_ok=True)
    paths.write_whole(path, json.dumps(plain(content), indent=2) + "\n")


def encoded(value):
    """Return the bytes JSON writes `value` as: what a fingerprint is made of."""
    return json.dumps(value).encode()


def plain(value):
    """Torna un valor tal com es pot escriure a JSON, sense perdre què era.

    Converteix les dates, les tuples i les claus, i deixa que qualsevol altra cosa faci
    fallar l'escriptura, en lloc d'escriure-la com a text sense dir-ho.
    """
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(item) for item in value]
    if isinstance(value, datetime.date):
        return str(value)
    return value
