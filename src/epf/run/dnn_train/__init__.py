"""The network's pass."""

from epf.run.shared.additivity.explanation_sum import summed
from epf.run.shared.dnn import network


def _fitted(X, y, parts, explained, seed, numbers, information_set):
    """Fit the network of a configuration and explain its explained rows.

    It explains the prediction of each hour against the training days, each column in
    its group of the resolved information set `information_set`.
    """
    import numpy as np

    from epf.run.dnn_train import attribution
    from epf.run.shared.additivity.additivity_tolerance import TOLERANCE
    from epf.run.shared.fitted_model import Fitted
    from epf.shared.groups.column_group import group
    from epf.shared.units import PRICE_UNITS

    training, validation, test, shown = (
        X.index.isin(days) for days in (*parts, explained)
    )
    fit = network.fit_rows(
        (X[training], y[training]),
        (X[validation], y[validation]),
        numbers,
        seed,
        predicting=(X[shown], X[training], X[test]),
        explaining=(X[training], X[shown]),
        scoring=False,
    )
    explanation = attribution.explained(X[shown], fit.explanation)
    shown_predicted, training_predicted, test_predicted = fit.predictions
    # The base plus the contributions returns the prediction of each row, and the base
    # is the mean of the prediction over all the training days. All in `float64`: in
    # `float32`, the mean of a thousand days strays further than the margin.
    total, _ = summed(explanation.base, explanation.values, 1)
    gap = max(
        np.abs(total - shown_predicted).max(),
        np.abs(
            explanation.base - training_predicted.mean(axis=0, dtype=np.float64)
        ).max(),
    )
    return Fitted(
        test_predicted.ravel(),
        y[test].to_numpy().ravel(),
        {
            "columns": np.array(explanation.columns),
            "groups": np.array(
                [group(column, information_set) for column in explanation.columns]
            ),
            "inputs": explanation.inputs,
            "unit": PRICE_UNITS,
            "values": explanation.values,
            "base": explanation.base,
            "epochs": fit.epoch,
        },
        gap,
        TOLERANCE,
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
    from epf.shared.family_folders import family_files

    X, y = built.daily
    parts = partition.partition(built, seed)
    explained = parts.test if explained_days is None else parts.test[:explained_days]
    rank = configuration["rank"]
    fitted = priced(
        _fitted(
            X, y, parts, explained, seed, configuration["numbers"], built.information
        ),
        built,
        parts.test,
    )
    path = folder / family_files.MODEL.format(seed=seed, rank=rank)
    save_model(path, parts, explained, fitted, rank)
    epochs = int(fitted.arrays["epochs"])
    why, ran = network.stopped(epochs, configuration["numbers"]["batch"])
    return f"{ran} epochs, the best at {epochs}; {STOPPED[why]}"


def _sums(found):
    """Return the network's sum on its file, `found`.

    The base plus the contributions, against the test prediction of the explained days.
    That of the base against the mean of the training days is only made in the pass: the
    file does not save its prediction.
    """
    from epf.run.shared.additivity.explained_prediction import explained_prediction
    from epf.shared.calendar.hours_per_day import HOURS_PER_DAY

    total, magnitude = summed(found["base"], found["values"], 1)
    return [
        (
            total.ravel(),
            magnitude.ravel(),
            explained_prediction(found, HOURS_PER_DAY),
        )
    ]
