"""The pass of the elastic net of Uniejewski et al. (2016)."""


def _fitted(X, y, parts, explained, numbers, information_set):
    """Fit the 24 models of a configuration and explain its explained rows.

    The penalty and the mixing are those of `numbers`, and the groups of the columns,
    those of the resolved information set `information_set`.
    """
    import numpy as np

    from epf.run import regression
    from epf.run.shared.additivity.additivity_tolerance import TRANSFORMED_TOLERANCE
    from epf.run.shared.fitted_model import Fitted
    from epf.shared.groups.column_group import group
    from epf.shared.units import TRANSFORMED_UNITS

    training, test, shown = (
        X.index.isin(days) for days in (parts.training, parts.test, explained)
    )
    model = regression.fit_rows(
        X[training], y[training], numbers["penalty"], numbers["mixing"]
    )
    explanation = regression.attribute_rows(model, X[shown])
    gap = np.abs(
        explanation.base + explanation.values.sum(axis=1) - explanation.transformed
    ).max()
    return Fitted(
        regression.predict_rows(model, X[test]).to_numpy(),
        y[test].to_numpy(),
        {
            "columns": np.array(explanation.values.columns, dtype=str),
            "groups": np.array(
                [
                    group(column, information_set)
                    for column in explanation.values.columns
                ]
            ),
            "inputs": X.loc[shown, explanation.values.columns].to_numpy(),
            "unit": TRANSFORMED_UNITS,
            "values": explanation.values.to_numpy(),
            "base": explanation.base.to_numpy(),
            "transformed": explanation.transformed.to_numpy(),
            "iterations": np.array(regression.iterations(model)),
        },
        gap,
        TRANSFORMED_TOLERANCE,
        stored=_sums,
    )


def train(family, folder, seed, configuration, explained_days, built):
    """Fit, check, score and save a configuration of a seed's plan.

    `explained_days` are the test days that are explained, all with `None`, and `built`
    the pass's matrices. It returns how the fit stopped, in a line.
    """
    from epf.run.shared import partition
    from epf.run.shared.priced import priced
    from epf.run.shared.record import save_model
    from epf.run.shared.stop_reasons import STOPPED
    from epf.shared.counted import counted
    from epf.shared.family_folders import family_files

    X, y = built.hourly
    parts = partition.partition(built, seed)
    explained = parts.test if explained_days is None else parts.test[:explained_days]
    rank = configuration["rank"]
    fitted = priced(
        _fitted(X, y, parts, explained, configuration["numbers"], built.information),
        built,
        parts.test,
    )
    path = folder / family_files.MODEL.format(seed=seed, rank=rank)
    save_model(path, parts, explained, fitted, rank)
    why, most = _stopped(fitted.arrays["iterations"])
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
