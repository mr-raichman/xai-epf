"""How a fitted network or tree is explained: SHAP.

An attribution is the share of the prediction each input takes, row by row, as arrays.
"""

import contextlib
import logging
from collections.abc import Generator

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
    with _quiet():
        explainer = shap.DeepExplainer(network, background)
        values = np.asarray(explainer.shap_values(rows, check_additivity=False))
    return values, np.asarray(explainer.expected_value)


@contextlib.contextmanager
def _quiet() -> Generator[None]:
    """Silence three harmless notes that explaining a network gives.

    The base and the sums of the explanation are checked once it is made, and Keras
    unwraps the list that SHAP passes it.
    """
    import warnings

    logger = logging.getLogger("shap")
    with warnings.catch_warnings():
        for start in (
            "Your TensorFlow version is newer than 2.4.0",
            "The structure of `inputs` doesn't match the expected structure",
        ):
            warnings.filterwarnings("ignore", start, UserWarning)
        logger.addFilter(_is_wanted)
        try:
            yield
        finally:
            logger.removeFilter(_is_wanted)


def _is_wanted(record: logging.LogRecord) -> bool:
    return not record.getMessage().startswith("Background dataset has")


def trees(model: object, rows: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Return the TreeSHAP attribution of a tree model's prediction of each of `rows`.

    The contributions, `(rows, columns)`, and the base, the same for every row.
    """
    explainer = shap.TreeExplainer(model)
    return explainer.shap_values(rows), float(np.ravel(explainer.expected_value)[0])


def tree_interactions(model: object, rows: pd.DataFrame) -> np.ndarray:
    """Return the interactions in each of `rows`, `(rows, columns, columns)`."""
    return shap.TreeExplainer(model).shap_interaction_values(rows)
