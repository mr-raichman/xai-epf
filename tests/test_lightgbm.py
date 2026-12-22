import numpy as np
import pandas as pd
import pytest

from epf.contract.split import split
from epf.models.lightgbm import search, train
from epf.models.lightgbm.hyperparameters import MIN_CHILD_WEIGHT, SUBSAMPLE_FREQ
from epf.models.lightgbm.train import fit_rows
from epf.outside import lightgbm
from epf.parameters import DEVELOPMENT, THREADS, seeded

# Les files i les columnes de la matriu on dos ajustos van donar arbres diferents, 1085
# dies de 24 hores i 98 columnes: una matriu petita no ho destapa mai.
ROWS, COLUMNS, TREES = 1085 * 24, 98, 200

# El punt amb què ho van fer: la taxa, inventada, i la resta, els valors per defecte de
# LightGBM.
POINT = {
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_depth": -1,
    "subsample": 1.0,
    "min_child_samples": 20,
}


def test_two_fits_on_the_same_rows_make_the_same_trees():
    """Sense `deterministic` i `force_row_wise`, fallava 8 vegades de 10 en repòs."""
    rng = np.random.default_rng(0)
    X = np.cumsum(rng.normal(size=(ROWS, COLUMNS)), axis=0)
    y = X[:, :10].sum(axis=1) + rng.normal(scale=5, size=ROWS)
    first, second = (
        fit_rows(X, y, POINT, TREES, 0, predicting=(X[:500],)) for _ in range(2)
    )
    assert np.array_equal(first.predictions[0], second.predictions[0])


def test_a_fit_seed_of_2_31_or_more_reaches_lightgbm_as_itself_less_2_32():
    """Retallada a 2^31 - 1, la seed de l'ajust seria la mateixa a dues particions."""
    seed = next(one for one in range(100) if seeded("fit", one) >= 2**31)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 5))
    y = X.sum(axis=1) + rng.normal(size=2000)

    def predicted(shift):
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
    """Amb una altra seed, la passada no ajustaria el que la cerca va puntuar."""

    class Stopped(Exception):
        """L'ajust fals s'atura aquí, un cop desada la seed."""

    seen = []

    def recorded(X, y, point, trees, seed, **keywords):
        seen.append(seed)
        raise Stopped

    monkeypatch.setattr(search, "fit_rows", recorded)
    monkeypatch.setattr(train, "fit_rows", recorded)
    days = pd.date_range(DEVELOPMENT[0], periods=14, freq="D")
    X = pd.DataFrame({"x": np.arange(len(days), dtype=float)}, index=days)
    y = pd.Series(np.zeros(len(days)), index=days)
    parts = split(3, DEVELOPMENT, {}, 1)
    with pytest.raises(Stopped):
        search.trial("lightgbm", POINT, (X, y), (X, y), 3)
    with pytest.raises(Stopped):
        train.fitted(X, y, np.array(["x"]), parts, parts.test, 3, POINT, False)
    assert seen == [3, 3]


@pytest.mark.parametrize("ceiling, why", [(5, "ceiling"), (None, "patience")])
def test_a_fits_stop_follows_from_the_trees_it_keeps(monkeypatch, ceiling, why):
    """Es desa el millor arbre: els que es fan, i per què, se'n dedueixen."""
    if ceiling is not None:
        monkeypatch.setattr(train, "MOST_TREES", ceiling)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 5))
    y = X.sum(axis=1) + rng.normal(size=2000)
    import lightgbm as library

    grown = []
    stopping = library.early_stopping

    def counted(*arguments, **keywords):
        callback = stopping(*arguments, **keywords)

        def counting(env):
            grown.append(env.iteration)
            callback(env)

        counting.order = callback.order
        return counting

    monkeypatch.setattr(library, "early_stopping", counted)
    fit = fit_rows(
        X[:1500], y[:1500], POINT, train.MOST_TREES, 0, validation=(X[1500:], y[1500:])
    )
    found, stopped_at = train.stopped(fit.trees)
    assert found == why
    assert stopped_at == len(grown)
