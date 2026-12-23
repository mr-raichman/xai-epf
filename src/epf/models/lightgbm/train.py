"""The tree's pass: how a configuration of a seed is fitted, scored and saved."""


def train(family, folder, seed, configuration, explained_days, built):
    """Ajusta, comprova, puntua i desa una configuració del pla d'una seed.

    `explained_days` són els dies de prova que s'expliquen, tots amb `None`, i `built`
    les matrius de la passada. Torna com s'ha aturat l'ajust, com `said`.
    """
    import numpy as np

    from epf import family_files
    from epf.contract import partition
    from epf.contract.record import save_model
    from epf.models.column_group import group
    from epf.models.lightgbm.attribution import fitted
    from epf.models.lightgbm.stop import said
    from epf.models.priced import priced

    X, y = built.hourly
    groups = np.array([group(column, built.information) for column in X.columns])
    parts = partition.partition(built, seed)
    explained = parts.test if explained_days is None else parts.test[:explained_days]
    rank = configuration["rank"]
    found = fitted(
        X,
        y,
        groups,
        parts,
        explained,
        seed,
        configuration["numbers"],
        with_interactions=rank == 0,
    )
    found = priced(found, built, parts.test)
    path = folder / family_files.MODEL.format(seed=seed, rank=rank)
    save_model(path, parts, explained, found, rank)
    return said(int(found.arrays["trees"]))
