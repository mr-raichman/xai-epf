import numpy as np
import pytest

from xai_epf.run.shared.dnn import network

# A small network and a short training: what is checked is the sum, which does not
# depend on how well fitted it is.
TUNED = {
    "hidden": [8, 8],
    "activation": ["relu", "softplus"],
    "learning_rate": 0.01,
    "batch": 16,
}


def rows(count, seed=0):
    """Return `count` rows, six columns and the dummies of the day, and their prices.

    The network reads the seven dummies in a single column.
    """
    import pandas as pd

    from xai_epf.shared.calendar.calendar_columns import DAY_OF_WEEK_COLUMNS
    from xai_epf.shared.calendar.hour_columns import HOUR_COLUMNS

    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        rng.normal(50, 20, size=(count, 6)), columns=[f"x{n}" for n in range(6)]
    )
    weights = rng.normal(size=(6, 24))
    y = pd.DataFrame(
        X.to_numpy() @ weights / 6 + rng.normal(size=(count, 24)), columns=HOUR_COLUMNS
    )
    week = len(DAY_OF_WEEK_COLUMNS)
    days = pd.DataFrame(
        np.eye(week)[np.arange(count) % week], columns=DAY_OF_WEEK_COLUMNS
    )
    return pd.concat([X, days], axis="columns"), y


def test_the_base_and_contributions_add_up_to_the_prediction():
    from xai_epf.run.dnn_train import attribution

    # The base and the contributions of DeepExplainer against the prediction of the
    # network, through the batch normalization of the input.
    X, y = rows(150)
    fit = network.fit_rows(
        (X[:120], y[:120]),
        (X[120:], y[120:]),
        TUNED,
        0,
        epochs=5,
        patience=2,
        predicting=[X[:5]],
        explaining=(X[:120], X[:5]),
    )
    explained = attribution.explained(X[:5], fit.explanation)
    assert explained.values.shape == (5, 7, 24)
    rebuilt = explained.base + explained.values.sum(axis=1)
    assert np.allclose(rebuilt, fit.predictions[0], atol=1e-3)


def test_a_trial_and_the_run_hand_the_networks_fit_the_same_seed(monkeypatch):
    """With another seed, the pass would not fit what the search scored."""
    from xai_epf.run.shared.partition.split import split
    from xai_epf.run import dnn_plan, dnn_search, dnn_train as dnn
    from xai_epf.parameters import DEVELOPMENT

    class Stopped(Exception):
        """The fake fit stops here, once the seed is saved."""

    seen = []

    def recorded(train, validate, tuned, seed, **keywords):
        seen.append(seed)
        raise Stopped

    monkeypatch.setattr(network, "fit_rows", recorded)
    X, y = rows(10)
    parts = split(3, DEVELOPMENT, {}, 1)
    for fit in (
        lambda: dnn_search._trial(dnn_plan._NAME, TUNED, (X, y), (X, y), 3),
        lambda: dnn._fitted(X, y, parts, parts.test, 3, TUNED, None),
    ):
        with pytest.raises(Stopped):
            fit()
    assert seen == [3, 3]


def test_a_fit_waits_as_many_weight_updates_at_any_batch(monkeypatch):
    """At batch 256, 50 epochs stopped a network still at its initial plateau."""
    import keras

    assert [network._patience_at(batch) for batch in (32, 64, 128, 256)] == [
        50,
        100,
        200,
        400,
    ]
    seen = []

    class Recorded(keras.callbacks.EarlyStopping):
        def __init__(self, **keywords):
            seen.append(keywords["patience"])
            super().__init__(**keywords)

    monkeypatch.setattr(keras.callbacks, "EarlyStopping", Recorded)
    X, y = rows(40)
    network.fit_rows(
        (X[:30], y[:30]), (X[30:], y[30:]), TUNED | {"batch": 64}, 0, epochs=1
    )
    assert seen == [100]


@pytest.mark.parametrize(
    "changed, why", [("EPOCHS", "ceiling"), ("PATIENCE_EPOCHS", "patience")]
)
def test_a_fits_stop_follows_from_the_epoch_it_keeps(monkeypatch, changed, why):
    """The best epoch is saved: those that are made, and why, are deduced from it."""
    # A ceiling of 3 epochs stops before the patience at batch 32; a patience of 2,
    # before the ceiling.
    from xai_epf.run import hyperparameters

    holder = network if changed == "EPOCHS" else hyperparameters
    monkeypatch.setattr(holder, changed, {"EPOCHS": 3, "PATIENCE_EPOCHS": 2}[changed])
    X, y = rows(150)
    tuned = TUNED | {"batch": 32}
    fitted, epochs = network.fit_rows(
        (X[:120], y[:120]), (X[120:], y[120:]), tuned, 0, epochs=network.EPOCHS
    )
    found, ran = network.stopped(epochs, tuned["batch"])
    assert found == why
    assert ran == len(fitted.history.history["val_loss"])
