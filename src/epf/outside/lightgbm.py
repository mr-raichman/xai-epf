"""The gradient boosting the model fits: LightGBM, with early stopping.

A model lives for one call: it is fitted, asked what the caller wants of it and let
go. What it hands up are arrays and numbers, never the model.
"""

import collections
from collections.abc import Sequence
from typing import Any

import pandas as pd

# What a model fitted tells: the trees it keeps, the prediction on each rows asked, and,
# if they were asked, the attribution of its prediction, the contributions and the base,
# and the interactions.
_Fit = collections.namedtuple("Fit", "trees predictions attribution interactions")

# All that LightGBM says of memory it could not have: the error of its C++, as the
# libraries of Linux and macOS name it, and that of Windows.
_NO_MEMORY = ("std::bad_alloc", "bad allocation")


def fitted(
    X: pd.DataFrame,
    y: pd.Series,
    point: dict[str, Any],
    trees: int,
    seed: int,
    subsample_freq: int,
    min_child_weight: float,
    threads: int,
    validation: tuple[pd.DataFrame, pd.Series],
    patience: int,
    predicting: Sequence[pd.DataFrame],
    explaining: pd.DataFrame | None,
    interacting: pd.DataFrame | None,
):
    """Return what a model of up to `trees` trees says, fitted on rows `X`, prices `y`.

    `point` is its hyperparameters: `learning_rate`, `num_leaves`, `max_depth`,
    `subsample`, taken by each `subsample_freq` trees, and `min_child_samples`, each
    leaf asking `min_child_weight` of weight besides. `seed` fixes which rows each tree
    takes when the point takes fewer than all, and `threads` run the fit. It stops when
    `patience` trees go without the loss on `validation`, a pair `(X, y)`, improving,
    and keeps the best. The prediction of each rows in `predicting` is returned in
    order; with `explaining`, the attribution of the prediction of those rows, the
    contributions and the base, which is the same for every row; and with `interacting`,
    the interaction values of those. `MemoryError` is raised where the machine has no
    memory left for it.
    """
    from lightgbm import LGBMRegressor, early_stopping
    from lightgbm.basic import LightGBMError

    from epf.outside import shap

    model = LGBMRegressor(
        n_estimators=trees,
        learning_rate=point["learning_rate"],
        num_leaves=point["num_leaves"],
        max_depth=point["max_depth"],
        subsample=point["subsample"],
        subsample_freq=subsample_freq,
        min_child_samples=point["min_child_samples"],
        min_child_weight=min_child_weight,
        # LightGBM reads the seed in a C++ `int`, and one of 2^31 or more enters it as
        # itself less 2^32.
        random_state=seed,
        n_jobs=threads,
        verbose=-1,
        # Without both, two fits of the same window do not give the same trees, and
        # the prediction does not show it because it follows one path a tree while
        # SHAP walks every path weighted by its cover.
        deterministic=True,
        force_row_wise=True,
    )
    X_validate, y_validate = validation
    try:
        model.fit(
            X,
            y,
            eval_X=X_validate,
            eval_y=y_validate,
            callbacks=[early_stopping(patience, verbose=False)],
        )
        return _Fit(
            model.best_iteration_,
            [model.predict(rows) for rows in predicting],
            None if explaining is None else shap.trees(model, explaining),
            None if interacting is None else shap.tree_interactions(model, interacting),
        )
    except LightGBMError as error:
        if str(error) in _NO_MEMORY:
            raise MemoryError from error
        raise
