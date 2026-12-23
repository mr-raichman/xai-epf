"""How far a family of a pass got, as its record and its files say it.

Its plan, the fits it misses and whether it is complete.
"""

from epf.shared.family_folders import family_record


def recorded(folder):
    """Return the plan of a family's record, or `None` if it has none yet.

    The plan is the configurations of each seed.
    """
    found = family_record.read(folder)
    if found is None:
        return None
    # JSON writes the keys as text.
    return {int(seed): planned for seed, planned in found["configurations"].items()}


def missing(folder):
    """Return the seeds that lack some fit.

    Each one, with the configurations that do not have their file, or have it without
    their seconds in the record.
    """
    timed = family_record.read(folder)["seconds"]
    absent = {
        seed: [
            one
            for one in planned
            if not _made(folder, seed, one["rank"], timed.get(str(seed), {}))
        ]
        for seed, planned in recorded(folder).items()
    }
    return {seed: lacking for seed, lacking in absent.items() if lacking}


def _made(folder, seed, rank, timed):
    """Say whether a fit of a seed is made, `timed` its seed's seconds, by rank."""
    from epf.shared.family_folders.fitted_files import fitted_file

    # The file is saved in the fit's process, and the seconds in the parent when it
    # returns: a Ctrl+C between the two left a fit that was not made again.
    return fitted_file(folder, seed, rank).exists() and str(rank) in timed


def complete(folder):
    """Say whether a family has a plan for each seed and no fit it lacks.

    A fit is lacking as `missing` says. A record without `settings` is of different
    code, and does not say so.
    """
    found = family_record.read(folder)
    if found is None or "settings" not in found:
        return False
    planned = {int(seed) for seed in found["configurations"]}
    return planned >= set(found["settings"]["SEEDS"]) and not missing(folder)
