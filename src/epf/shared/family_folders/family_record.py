"""The record in a family's folder of a pass: how it was planned and what it took."""

from epf.outside import json
from epf.shared.family_folders.family_files import FAMILY_RECORD


def read(folder):
    """Return the record of a family, by its folder, or `None` if it has none yet."""
    path = folder / FAMILY_RECORD
    return json.read(path) if path.exists() else None


def write(folder, found):
    """Write the record of a family, `found`, whole or not at all."""
    json.write(folder / FAMILY_RECORD, found)


def of_pass(where):
    """Return the record of each family of a pass that has one."""
    return [json.read(path) for path in sorted(where.glob(f"*/{FAMILY_RECORD}"))]
