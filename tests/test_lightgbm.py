import numpy as np
import pytest

from xai_epf.run.tree import fit_rows

# The rows and the columns of the matrix where two fits gave different trees, 1085
# days of 24 hours and 98 columns: a small matrix never uncovers it.
ROWS, COLUMNS, TREES = 1085 * 24, 98, 200

# The point they did it with: the rate, made up, and the rest, the default values of
# LightGBM.
POINT = {
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_depth": -1,
    "subsample": 1.0,
    "min_child_samples": 20,
}


def test_two_fits_on_the_same_rows_make_the_same_trees():
    """Without `deterministic` and `force_row_wise`, it failed 8 times of 10 at rest."""
    rng = np.random.default_rng(0)
    X = np.cumsum(rng.normal(size=(ROWS, COLUMNS)), axis=0)
    y = X[:, :10].sum(axis=1) + rng.normal(scale=5, size=ROWS)
    first, second = (
        fit_rows(X, y, POINT, TREES, 0, predicting=(X[:500],)) for _ in range(2)
    )
    assert np.array_equal(first.predictions[0], second.predictions[0])


def test_a_fit_seed_of_2_31_or_more_reaches_lightgbm_as_itself_less_2_32():
    """Cut to 2^31 - 1, the seed of the fit would be the same at two partitions."""
    from xai_epf.shared.seeded import seeded

    seed = next(one for one in range(100) if seeded("fit", one) >= 2**31)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 5))
    y = X.sum(axis=1) + rng.normal(size=2000)

    def predicted(shift):
        from xai_epf.run.hyperparameters import MIN_CHILD_WEIGHT, SUBSAMPLE_FREQ
        from xai_epf.outside import lightgbm
        from xai_epf.parameters import THREADS

        return lightgbm.fitted(
            X,
            y,
            POINT | {"subsample": 0.5},
            20,
            seeded("fit", seed) + shift,
            SUBSAMPLE_FREQ,
            MIN_CHILD_WEIGHT,
            THREADS,
            predicting=(X[:100],),
        ).predictions[0]

    assert np.array_equal(predicted(0), predicted(-(2**32)))
    assert not np.array_equal(predicted(0), predicted(1))


def test_a_trial_and_the_run_hand_the_fit_the_same_seed(monkeypatch):
    """With another seed, the pass would not fit what the search scored."""
    import pandas as pd

    from xai_epf.run.shared.partition.split import split
    from xai_epf.run import attribution, lightgbm_search, tree
    from xai_epf.parameters import DEVELOPMENT

    class Stopped(Exception):
        """The fake fit stops here, once the seed is saved."""

    seen = []

    def recorded(X, y, point, trees, seed, **keywords):
        seen.append(seed)
        raise Stopped

    monkeypatch.setattr(tree, "fit_rows", recorded)
    days = pd.date_range(DEVELOPMENT[0], periods=14, freq="D")
    X = pd.DataFrame({"x": np.arange(len(days), dtype=float)}, index=days)
    y = pd.Series(np.zeros(len(days)), index=days)
    parts = split(3, DEVELOPMENT, {}, 1)
    with pytest.raises(Stopped):
        lightgbm_search._trial("lightgbm", POINT, (X, y), (X, y), 3)
    with pytest.raises(Stopped):
        attribution.fitted(X, y, np.array(["x"]), parts, parts.test, 3, POINT, False)
    assert seen == [3, 3]


@pytest.mark.parametrize("ceiling, why", [(5, "ceiling"), (None, "patience")])
def test_a_fits_stop_follows_from_the_trees_it_keeps(monkeypatch, ceiling, why):
    """The best tree is saved: those that are made, and why, are deduced from it."""
    from xai_epf.run import hyperparameters, stop

    if ceiling is not None:
        monkeypatch.setattr(hyperparameters, "MOST_TREES", ceiling)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 5))
    y = X.sum(axis=1) + rng.normal(size=2000)
    model = fit_rows(
        X[:1500],
        y[:1500],
        POINT,
        hyperparameters.MOST_TREES,
        0,
        validation=(X[1500:], y[1500:]),
    )
    found, grown = stop._stopped(model.best_iteration_)
    assert found == why
    assert grown == len(model.evals_result_["valid_0"]["l2"])
