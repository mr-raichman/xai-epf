"""Which fitted model of a family its figures draw: the first with contributions."""


def first_explained(folder):
    """Torna la seed i el fitxer del primer model d'una família amb contribucions.

    En ordre de seed i de configuració: la millor configuració de la primera seed, si
    en té alguna. `None` si cap model no en té.
    """
    import numpy as np

    from epf.shared.family_folders.fitted_files import fitted_files

    for (seed, _), path in fitted_files(folder).items():
        with np.load(path) as model:
            if np.any(model["values"]):
                return seed, path
    return None
