"""How a model's attribution is computed: SHAP, of a network and of a tree.

An attribution is the share of the prediction each input takes, row by row, as arrays.
What it explains is the model of the library that fitted it, handed in by that
library's owner and never kept.
"""

import numpy as np
import pandas as pd
import shap


def deep(
    network: object, background: np.ndarray, rows: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the attribution of a neural network's prediction of each of `rows`.

    The contributions, `(rows, columns, outputs)`, and the base of each output, the
    network's mean prediction on `background`, the rows the explainer is made from.
    """
    from xai_epf.outside import logging, warnings

    # Three harmless notes: the base and the sums of the explanation are checked by
    # its caller, and Keras unwraps the list that shap passes it.
    with warnings.ignored(
        "Your TensorFlow version is newer than 2.4.0",
        "The structure of `inputs` doesn't match the expected structure",
    ):
        # The third is a line of the logger of shap, and no warning.
        with logging.dropped("shap", "Background dataset has"):
            explainer = shap.DeepExplainer(network, background)
        values = np.asarray(explainer.shap_values(rows, check_additivity=False))
    return values, np.asarray(explainer.expected_value)


def trees(model: object, rows: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Return the TreeSHAP attribution of a tree model's prediction of each of `rows`.

    The contributions, `(rows, columns)`, and the base, the same for every row.
    """
    explainer = shap.TreeExplainer(model)
    return explainer.shap_values(rows), float(np.ravel(explainer.expected_value)[0])


def tree_interactions(model: object, rows: pd.DataFrame) -> np.ndarray:
    """Return the interaction values of a tree model's prediction of each of `rows`.

    They are `(rows, columns, columns)`.
    """
    return shap.TreeExplainer(model).shap_interaction_values(rows)
