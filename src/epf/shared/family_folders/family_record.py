"""The record in a family's folder of a pass: how it was planned and what it took."""

from pathlib import Path

from epf.door import Door
from epf.outside import json
from epf.shared.family_folders.family_files import FAMILY_RECORD


def write(door: Door, folder: Path, found) -> None:
    """Write the record of a family, `found`, whole or not at all."""
    json.write(door, folder / FAMILY_RECORD, found)


def of_pass(door: Door, where: Path):
    """Return the record of each family of a pass that has one, by its folder's name."""
    return {
        path.parent.name: json.read(door, path)
        for path in door.glob(where, f"*/{FAMILY_RECORD}")
    }
