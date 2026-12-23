"""How alike the models of a family rank the groups, pair by pair, by Spearman."""


def spearman_pairs(table):
    """Torna la correlació de Spearman de les parts dels grups de cada parell de models.

    `table` dona les parts de cada model d'una família amb alguna contribució,
    `(models, grups)`.
    """
    import numpy as np

    from epf.outside import scipy

    if len(table) < 2:
        return np.array([])
    found = np.atleast_2d(scipy.rank_correlations(table))
    return found[np.triu_indices_from(found, k=1)]
