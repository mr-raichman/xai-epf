"""How alike the models of a family rank the groups, pair by pair, by Spearman."""

import numpy as np


def spearman_pairs(table: np.ndarray) -> np.ndarray:
    """Return the Spearman correlation of the groups' shares of each pair of models.

    `table` gives the shares of each model of a family with some contribution,
    `(models, groups)`.
    """
    from xai_epf.outside import scipy

    pairs = np.triu_indices(len(table), k=1)
    # Without any pair, as of a single model, there is nothing to correlate.
    if not len(pairs[0]):
        return np.array([])
    return scipy.rank_correlations(table)[pairs]
