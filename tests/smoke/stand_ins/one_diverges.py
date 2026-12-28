"""The elastic net diverges at one of its mixings, that of a trial of each seed."""

import multiprocessing
from unittest import mock

import numpy as np

if multiprocessing.current_process().name != "MainProcess":
    from sklearn.linear_model import ElasticNet

    fit = ElasticNet.fit

    def fitted(self: ElasticNet, matrix: np.ndarray, target: np.ndarray) -> ElasticNet:
        fit(self, matrix, target)
        if self.l1_ratio == 0.25:
            self.intercept_ = np.inf
        return self

    mock.patch.object(ElasticNet, "fit", fitted).start()
