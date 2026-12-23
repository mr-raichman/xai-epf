"""The elastic net's fit of a configuration with its attribution, hour by hour.

The one of Uniejewski et al. (2016).
"""

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from epf.run.linear_attribution import LinearAttribution


def fitted(X, y, parts, explained, numbers, information_set):
    """Fit the 24 models of a configuration and explain its explained rows.

    The penalty and the mixing are those of `numbers`, and the groups of the columns,
    those of the resolved information set `information_set`.
    """
    from epf.run import regression
    from epf.run.shared.additivity.additivity_tolerance import TRANSFORMED_TOLERANCE
    from epf.run.shared.additivity.explanation_sum import strayed
    from epf.run.shared.fitted_model import Fitted

    training, test, shown = (
        X.index.isin(days) for days in (parts.training, parts.test, explained)
    )
    model: regression.Hours = regression.fit_rows(
        X[training], y[training], numbers["penalty"], numbers["mixing"]
    )
    attributed = regression.attribute_rows(model, X[shown])
    iterations = np.array(regression.iterations(model))
    return Fitted(
        regression.predict_rows(model, X[test]).to_numpy(),
        y[test].to_numpy(),
        _saved(X[shown], attributed, information_set) | {"iterations": iterations},
        strayed(attributed.base, attributed.values, 1, attributed.transformed),
        TRANSFORMED_TOLERANCE,
        stored=_sums,
        said=_said(iterations),
    )


def _saved(
    X: pd.DataFrame, attributed: LinearAttribution, information_set
) -> dict[str, ArrayLike]:
    """Return what a fitted model saves of the attribution of the explained rows."""
    from epf.shared.groups.column_group import groups
    from epf.shared.units import TRANSFORMED_UNITS

    columns = attributed.values.columns
    return {
        "columns": np.array(columns, dtype=str),
        "groups": groups(columns, information_set.series),
        "inputs": X[columns].to_numpy(),
        "unit": TRANSFORMED_UNITS,
        "values": attributed.values.to_numpy(),
        "base": attributed.base.to_numpy(),
        "transformed": attributed.transformed.to_numpy(),
    }


def _said(iterations) -> str:
    """Return how the models of the hours stopped, in a line."""
    from epf.run.shared.stop_reasons import STOPPED
    from epf.shared.counted import counted

    why, most = _stopped(iterations)
    made = counted(most, "iteration", "iterations")
    return f"at most {made} in one of the hours; {STOPPED[why]}"


def _sums(found):
    """Return the elastic net's sum on its file, in the transformed space."""
    from epf.run.shared.additivity.explanation_sum import summed

    return [(*summed(found["base"], found["values"], 1), found["transformed"])]


def _stopped(iterations):
    """Return why the models of the hours stop, and the iterations of the longest.

    `iterations` are those of each hour. By `"ceiling"`, `MAX_ITER`, if some hour
    reaches it, and if not by `"tolerance"`, that of the coordinate descent.
    """
    from epf.run.hyperparameters import MAX_ITER

    most = max(iterations)
    return ("ceiling" if most >= MAX_ITER else "tolerance"), most
