"""Which fitted model of a family its figures draw: the first with contributions."""


def first_explained(folder):
    """Return the seed and the file of the first model of a family with contributions.

    In order of seed and of configuration: the best configuration of the first seed, if
    it has any. `None` if no model has any.
    """
    import numpy as np

    from epf.shared.family_folders.fitted_files import fitted_files

    for (seed, _), path in fitted_files(folder).items():
        with np.load(path) as model:
            if np.any(model["values"]):
                return seed, path
    return None
