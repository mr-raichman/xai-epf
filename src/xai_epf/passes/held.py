"""What a pass holds of each family: its record, its fitted models, if complete."""

from pathlib import Path
from typing import NamedTuple

from xai_epf.passes.family_record import FamilyRecord
from xai_epf.system import System


class Held(NamedTuple):
    """`records` has a family the code no longer has too, of a pass begun by other code.

    `files` are the fitted models of each family that has any, by seed and rank.
    """

    records: dict[str, FamilyRecord]
    files: dict[str, dict[tuple[int, int], Path]]
    complete: list[str]


def read(system: System, where: Path) -> Held:
    from xai_epf.models import families
    from xai_epf.passes import family_record, folder

    records = {
        family: family_record.read(system, path)
        for family, path in folder.records(system, where).items()
    }
    files = {
        family: folder.fitted_models(system, where, family) for family in families.EVERY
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
