"""How the fitting rows of an hour are made of their matrix, for the tests of them."""

import numpy as np

from xai_epf.passes.models.elastic_net import regression


def hour(matrix: np.ndarray, target: np.ndarray) -> regression._PreparedHour:
    """Return the rows of an hour as a model is fitted on them, `matrix` as it stands.

    How they came of the hourly matrix is of no use to what reads them.
    """
    from xai_epf.passes.models.elastic_net.scaling import Scaler

    unread = Scaler(np.array([[-1.0], [0.0], [1.0]]), ["price"], std_where_flat=False)
    standard = regression._Standard(matrix.mean(axis=0), matrix.std(axis=0))
    design = regression._Design([], unread, standard, unread)
    return regression._PreparedHour(design, matrix, target)
