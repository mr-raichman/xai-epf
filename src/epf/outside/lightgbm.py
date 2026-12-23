"""The gradient boosting the model fits: LightGBM, with early stopping.

A model lives for one call: it is fitted, asked what the caller wants of it and let
go. What it hands up are arrays and numbers, never the model.
"""

import collections

# What a model fitted tells: the trees it keeps, where it stopped early, the
# prediction on each rows asked, and, if they were asked, the attribution of its
# prediction, the contributions and the base, and the interactions.
_Fit = collections.namedtuple("Fit", "trees predictions attribution interactions")

# All that LightGBM says of memory it could not have: the error of its C++, as the
# libraries of Linux and macOS name it, and that of Windows.
_NO_MEMORY = ("std::bad_alloc", "bad allocation")


def fitted(
    X,
    y,
    point,
    trees,
    seed,
    subsample_freq,
    min_child_weight,
    threads,
    validation=None,
    patience=None,
    predicting=(),
    explaining=None,
    interacting=None,
):
    """Return what a model of up to `trees` trees says, fitted on rows `X`, prices `y`.

    `point` is its hyperparameters: `learning_rate`, `num_leaves`, `max_depth`,
    `subsample`, taken by each `subsample_freq` trees, and `min_child_samples`, each
    leaf asking `min_child_weight` of weight besides. `seed` fixes which rows each tree
    takes when the point takes fewer than all, and `threads` run the fit. With
    `validation`, a pair `(X, y)`, `trees` is a ceiling: the fit stops when `patience`
    trees go without the validation loss improving, and keeps the best. The
    prediction of each rows in `predicting` is returned in order; with `explaining`,
    the attribution of the prediction of those rows, the contributions and the base,
    which is the same for every row; and with `interacting`, the interaction values of
    those. `MemoryError` is raised where the machine has no memory left for it.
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
    try:
        if validation is None:
            model.fit(X, y)
            kept = None
        else:
            X_validate, y_validate = validation
            model.fit(
                X,
                y,
                eval_X=X_validate,
                eval_y=y_validate,
                callbacks=[early_stopping(patience, verbose=False)],
            )
            kept = model.best_iteration_
        return _Fit(
            kept,
            [model.predict(rows) for rows in predicting],
            None if explaining is None else shap.trees(model, explaining),
            None if interacting is None else shap.tree_interactions(model, interacting),
        )
    except LightGBMError as error:
        if str(error) in _NO_MEMORY:
            raise MemoryError from error
        raise
