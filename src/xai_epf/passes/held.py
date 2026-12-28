"""What a pass holds of each family: its record, its fitted models, if complete."""

from pathlib import Path
from typing import NamedTuple

from xai_epf.door import Door
from xai_epf.passes.family_record import FamilyRecord


class Held(NamedTuple):
    """What the folder of a pass holds.

    `records` has a family the code no longer has too, from a pass begun with different
    code. `files` are the fitted models of each family that has any, by seed and rank,
    and `complete` the families that miss none, in the order of all of them.
    """

    records: dict[str, FamilyRecord]
    files: dict[str, dict[tuple[int, int], Path]]
    complete: list[str]


def read(door: Door, where: Path) -> Held:
    from xai_epf.passes import family_record, folder
    from xai_epf.passes.models import families

    records = {
        family: family_record.read(door, path)
        for family, path in folder.records(door, where).items()
    }
    files = {
        family: folder.fitted_models(door, where, family) for family in families.EVERY
    }
    return Held(
        records,
        {family: found for family, found in files.items() if found},
        [
            family
            for family, found in files.items()
            if family in records and records[family].complete(found)
        ],
    )
