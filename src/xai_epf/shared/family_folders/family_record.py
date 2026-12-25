"""The record in a family's folder of a pass: how it was planned and what it took."""

from pathlib import Path
from typing import Any

from xai_epf.door import Door
from xai_epf.outside import json
from xai_epf.shared.family_folders.family_files import FAMILY_RECORD


def write(door: Door, folder: Path, found: dict[str, Any]) -> None:
    """Write the record of a family, `found`, whole or not at all."""
    json.write(door, folder / FAMILY_RECORD, found)


def of_pass(door: Door, where: Path) -> dict[str, dict[str, Any]]:
    """Return the record of each family of a pass that has one, by its folder's name."""
    return {
        path.parent.name: json.read(door, path)
        for path in door.glob(where, f"*/{FAMILY_RECORD}")
    }
