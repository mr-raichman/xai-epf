"""The file of each fitted model of a family, found by seed and configuration."""


def fitted_files(folder):
    """Return the file of each fitted model of a family, by `(seed, configuration)`.

    In order of seed and of configuration, from the first of the first seed, its best.
    """
    from epf.shared.family_folders import family_files

    found = {
        tuple(int(part) for part in path.stem.split("_")[1:]): path
        for path in folder.glob(family_files.MODEL.format(seed="*", rank="*"))
    }
    return dict(sorted(found.items()))
