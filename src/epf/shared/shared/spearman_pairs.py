"""How alike the models of a family rank the groups, pair by pair, by Spearman."""


def spearman_pairs(table):
    """Return the Spearman correlation of the groups' shares of each pair of models.

    `table` gives the shares of each model of a family with some contribution,
    `(models, groups)`.
    """
    import numpy as np

    from epf.outside import scipy

    if len(table) < 2:
        return np.array([])
    found = np.atleast_2d(scipy.rank_correlations(table))
    return found[np.triu_indices_from(found, k=1)]
