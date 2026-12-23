"""The file of each fitted model of a family, by its seed and its configuration."""

from epf.shared.family_folders.family_files import MODEL


def fitted_file(folder, seed, rank):
    """Return the file of the fitted model of a seed and a configuration, by its rank.

    `folder` is the family's, and the file may not be there yet.
    """
    return folder / MODEL.format(seed=seed, rank=rank)


def fitted_files(folder):
    """Return the file of each fitted model of a family, by `(seed, configuration)`.

    In order of seed and of configuration, from the first of the first seed, its best.
    """
    found = {
        tuple(int(part) for part in path.stem.split("_")[1:]): path
        for path in folder.glob(MODEL.format(seed="*", rank="*"))
    }
    return dict(sorted(found.items()))
