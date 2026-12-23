"""The elastic net's fit of a configuration with its attribution, hour by hour.

The one of Uniejewski et al. (2016).
"""


def fitted(X, y, parts, explained, numbers, information_set):
    """Fit the 24 models of a configuration and explain its explained rows.

    The penalty and the mixing are those of `numbers`, and the groups of the columns,
    those of the resolved information set `information_set`.
    """
    import numpy as np

    from epf.run import regression
    from epf.run.shared.additivity.additivity_tolerance import TRANSFORMED_TOLERANCE
    from epf.run.shared.additivity.explanation_sum import strayed
    from epf.run.shared.fitted_model import Fitted
    from epf.shared.groups.column_group import groups
    from epf.shared.units import TRANSFORMED_UNITS

    training, test, shown = (
        X.index.isin(days) for days in (parts.training, parts.test, explained)
    )
    model = regression.fit_rows(
        X[training], y[training], numbers["penalty"], numbers["mixing"]
    )
    explanation = regression.attribute_rows(model, X[shown])
    iterations = np.array(regression.iterations(model))
    return Fitted(
        regression.predict_rows(model, X[test]).to_numpy(),
        y[test].to_numpy(),
        {
            "columns": np.array(explanation.values.columns, dtype=str),
            "groups": groups(explanation.values.columns, information_set),
            "inputs": X.loc[shown, explanation.values.columns].to_numpy(),
            "unit": TRANSFORMED_UNITS,
            "values": explanation.values.to_numpy(),
            "base": explanation.base.to_numpy(),
            "transformed": explanation.transformed.to_numpy(),
            "iterations": iterations,
        },
        strayed(explanation.base, explanation.values, 1, explanation.transformed),
        TRANSFORMED_TOLERANCE,
        stored=_sums,
        said=_said(iterations),
    )


def _said(iterations):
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
