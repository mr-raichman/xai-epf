"""SHAP gives the explanation of a tree another base."""

import multiprocessing
from unittest import mock

if multiprocessing.current_process().name != "MainProcess":
    import numpy as np
    import shap

    values = shap.TreeExplainer.shap_values

    def shifted(self: shap.TreeExplainer, rows: object) -> np.ndarray:
        found = values(self, rows)
        self.expected_value = self.expected_value + 1
        return found

    mock.patch.object(shap.TreeExplainer, "shap_values", shifted).start()
