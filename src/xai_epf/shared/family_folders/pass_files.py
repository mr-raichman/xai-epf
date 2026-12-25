"""How a pass stands on disk: each family's record, its fitted models, if complete."""

from pathlib import Path
from typing import Any

from xai_epf.door import Door


def read(
    door: Door, where: Path
) -> tuple[
    dict[str, dict[str, Any]], dict[str, dict[tuple[int, int], Path]], list[str]
]:
    """Return what the folder of a pass, `where`, holds of its families.

    The record of each folder that has one, by its name; the file of each fitted model
    of each family that has any, as `fitted_files` says; and the families that are
    complete, as `completion.complete` says, in order. The folder of a family the code
    no longer has, from a pass begun with different code, gives its record alone.
    """
    from xai_epf.shared import families
    from xai_epf.shared.family_folders import completion, family_record
    from xai_epf.shared.family_folders.fitted_files import fitted_files

    records = family_record.of_pass(door, where)
    found = {family: fitted_files(door, where / family) for family in families.EVERY}
    complete = [
        family
        for family, files in found.items()
        if completion.complete(records.get(family), files)
    ]
    return (
        records,
        {family: files for family, files in found.items() if files},
        complete,
    )
