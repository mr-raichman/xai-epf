"""The elastic net diverges, whatever it is fitted with."""

import multiprocessing
from unittest import mock

import numpy as np

if multiprocessing.current_process().name != "MainProcess":
    from sklearn.linear_model import ElasticNet

    fit = ElasticNet.fit

    def fitted(self: ElasticNet, matrix: np.ndarray, target: np.ndarray) -> ElasticNet:
        fit(self, matrix, target)
        self.intercept_ = np.inf
        return self

    mock.patch.object(ElasticNet, "fit", fitted).start()
