"""The scores of a fitted model, its R² and its MAE over all its rows together."""

import numpy as np

from epf.shared.counted import counted


def scored(predicted, actual):
    """Return the R² and the MAE of all the rows together.

    It fails with an absent actual price, and refuses a prediction that is not a finite
    number: a single NaN would turn both scores NaN without saying so.
    """
    from epf import Refusal
    from epf.run.shared.mae import mae

    predicted, actual = np.asarray(predicted), np.asarray(actual)
    _fail_on_absent(actual)
    wrong = int((~np.isfinite(predicted)).sum())
    if wrong:
        values = counted(wrong, "non-finite value", "non-finite values")
        raise Refusal(f"the prediction has {values}")
    error = predicted - actual
    spread = actual - np.mean(actual)
    return {
        "r2": float(1 - np.sum(error**2) / np.sum(spread**2)),
        "mae": mae(predicted, actual),
    }


def _fail_on_absent(actual):
    """Fail if the actual price has any absent value, and say how many.

    A NaN would turn the whole measure NaN, or would make it skip the hour and report it
    as if it were clean, depending on how it was averaged.
    """
    absent = int(np.isnan(np.asarray(actual)).sum())
    # Only an error of the code reaches here, and the count is enough: the dataset has
    # no absent price within its stretch, and each series is read trimmed to its own.
    if absent:
        values = counted(absent, "absent value", "absent values")
        raise ValueError(f"the actual price has {values}")
