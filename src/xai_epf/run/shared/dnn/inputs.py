"""The network's inputs: the matrix with the day of the week in one column."""

import pandas as pd


def inputs(X: pd.DataFrame) -> pd.DataFrame:
    """Return the network's inputs, `X` with `DAY_OF_WEEK` for the seven dummies."""
    from xai_epf.shared.calendar.calendar_columns import (
        DAY_OF_WEEK,
        DAY_OF_WEEK_COLUMNS,
    )

    found = X.drop(columns=DAY_OF_WEEK_COLUMNS).astype(float)
    # The day of the week of the day predicted, from Monday 0 to Sunday 6, in a single
    # column as in the article's code, which by mistake puts a function of the row
    # number there.
    found.insert(
        0, DAY_OF_WEEK, X[DAY_OF_WEEK_COLUMNS].to_numpy().argmax(axis=1).astype(float)
    )
    return found
