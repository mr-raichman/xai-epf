"""The file of each fitted model of a family, found by seed and configuration."""


def fitted_files(folder):
    """Torna el fitxer de cada model ajustat d'una família, per `(seed, configuració)`.

    En ordre de seed i de configuració, del primer de la primera seed, la seva millor.
    """
    from epf.shared.family_folders import family_files

    found = {
        tuple(int(part) for part in path.stem.split("_")[1:]): path
        for path in folder.glob(family_files.MODEL.format(seed="*", rank="*"))
    }
    return dict(sorted(found.items()))
