"""How far a family of a pass got, as its record and its files say it.

Its plan, the fits it misses and whether it is complete.
"""

from epf.outside import json
from epf.shared.family_folders import family_files


def recorded(folder):
    """Return the plan of a family's record, or `None` if it has none yet.

    The plan is the configurations of each seed.
    """
    path = folder / family_files.FAMILY_RECORD
    if not path.exists():
        return None
    found = json.read(path)["configurations"]
    # JSON writes the keys as text.
    return {int(seed): planned for seed, planned in found.items()}


def missing(folder):
    """Return the seeds that lack some fit.

    Each one, with the configurations that do not have their file, or have it without
    their seconds in the record.
    """
    path = folder / family_files.FAMILY_RECORD
    timed = json.read(path)["seconds"]
    found = {}
    for seed, planned in recorded(folder).items():
        absent = [
            one
            for one in planned
            # The file is saved in the fit's process, and the seconds in the parent when
            # it returns: a Ctrl+C between the two left a fit that was not made again.
            if not (
                folder / family_files.MODEL.format(seed=seed, rank=one["rank"])
            ).exists()
            or str(one["rank"]) not in timed.get(str(seed), {})
        ]
        if absent:
            found[seed] = absent
    return found


def complete(folder):
    """Say whether a family has a plan for each seed and no fit it lacks.

    A fit is lacking as `missing` says. A record without `settings` is of different
    code, and does not say so.
    """
    path = folder / family_files.FAMILY_RECORD
    if not path.exists():
        return False
    found = json.read(path)
    if "settings" not in found:
        return False
    planned = {int(seed) for seed in found["configurations"]}
    return planned >= set(found["settings"]["SEEDS"]) and not missing(folder)
