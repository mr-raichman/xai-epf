"""The tree itself, fitted with LightGBM and asked before it is let go."""

from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from xai_epf.passes.models.family import Rows

# All that LightGBM says of memory it could not have: the error of its C++, as the
# libraries of Linux and macOS name it, and that of Windows.
_NO_MEMORY = ("std::bad_alloc", "bad allocation")


class TreeFit(NamedTuple):
    """The trees it keeps, and what was asked of it, each in the order asked.

    An attribution is the contributions and the base, the same for every row.
    """

    trees: int
    predictions: list[np.ndarray]
    attributions: list[tuple[np.ndarray, float]]
    interactions: list[np.ndarray]


def fit_rows(
    training: Rows,
    validation: Rows,
    numbers: dict[str, Any],
    seed: int,
    *,
    predicting: Sequence[pd.DataFrame],
    explaining: Sequence[pd.DataFrame],
    interacting: Sequence[pd.DataFrame],
) -> TreeFit:
    """Fit a point of the grid, `numbers`, and have it say what is asked of it.

    It keeps the best of its trees by the loss on `validation`. `seed` is that of the
    partition.
    """
    from lightgbm import LGBMRegressor, early_stopping
    from lightgbm.basic import LightGBMError

    from xai_epf.outside import shap
    from xai_epf.parameters import THREADS
    from xai_epf.passes.models.lightgbm.hyperparameters import (
        MIN_CHILD_WEIGHT,
        MOST_TREES,
        PATIENCE,
        SUBSAMPLE_FREQ,
    )
    from xai_epf.seeds import seeded

    model = LGBMRegressor(
        n_estimators=MOST_TREES,
        learning_rate=numbers["learning_rate"],
        num_leaves=numbers["num_leaves"],
        max_depth=numbers["max_depth"],
        subsample=numbers["subsample"],
        subsample_freq=SUBSAMPLE_FREQ,
        min_child_samples=numbers["min_child_samples"],
        min_child_weight=MIN_CHILD_WEIGHT,
        # LightGBM reads the seed in a C++ `int`, and one of 2^31 or more enters it as
        # itself less 2^32.
        random_state=seeded("fit", seed),
        n_jobs=THREADS,
        verbose=-1,
        # Without both, two fits on the same rows do not give the same trees, and
        # the prediction does not show it because it follows one path a tree while
        # SHAP walks every path weighted by its cover.
        deterministic=True,
        force_row_wise=True,
    )
    try:
        model.fit(
            training.X,
            training.y,
            eval_X=validation.X,
            eval_y=validation.y,
            callbacks=[early_stopping(PATIENCE, verbose=False)],
        )
        return TreeFit(
            model.best_iteration_,
            [model.predict(rows) for rows in predicting],
            [shap.trees(model, rows) for rows in explaining],
            [shap.tree_interactions(model, rows) for rows in interacting],
        )
    except LightGBMError as error:
        if str(error) in _NO_MEMORY:
            raise MemoryError from error
        raise
