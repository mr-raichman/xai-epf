import datetime
import math
import types

import optuna
import pandas as pd
import pytest

from epf import Refusal
from epf.run.searches import opened, told
from epf.run.shared.partition.split import split
from epf.run.searcher import Searcher
from epf.shared.information_sets.resolved_set import resolved
from epf.run import _abandoned, _asked, _configurations, _folder, _tried

# Un període curt de setmanes senceres, de dimarts a dilluns, amb una setmana suprimida.
PERIOD = (datetime.date(2019, 1, 1), datetime.date(2019, 7, 29))
DELETED = tuple(pd.date_range("2019-04-30", "2019-05-06", freq="D").date)

# Les matrius d'una cerca, de les quals els studies llegeixen els dies suprimits i
# l'information set.
BUILT = types.SimpleNamespace(deleted=DELETED, information=resolved("WITH_PRICE"))

# Les empremtes que desa cada trial.
FINGERPRINTS = {
    "code": "codi",
    "dataset": "conjunt",
    "matrices": "matrius",
    "environment": "biblioteques",
}


def _table():
    """Torna `(X, y)` de `PERIOD`: una columna que compta els dies, i un preu zero."""
    import numpy as np

    days = pd.date_range(*PERIOD, freq="D")
    return (
        pd.DataFrame({"x": np.arange(len(days), dtype=float)}, index=days),
        pd.Series(np.zeros(len(days)), index=days),
    )


def _searcher(grid, seen):
    """Torna un cercador com el `*_search.py` d'un model, que no ajusta res.

    Desa a `seen` els dies que veu cada trial, i la puntuació és el valor proposat.
    """

    def drawn(family, trial):
        if grid is None:
            return trial.real("value", 0.0, 1.0)
        return trial.categorical("value", grid["value"])

    def trial(family, drawn, train, validate, seed):
        seen.append((train[0].index, validate[0].index))
        return {"value": drawn}, float(drawn), {}

    return Searcher(
        matrix="daily",
        grid=grid,
        space=grid or {"value": (0.0, 1.0)},
        fixed={"patience": 1},
        drawn=drawn,
        trial=trial,
    )


def _study(store, searcher, X, y, parts, seed, trials):
    """Fa en aquest procés els trials que falten fins a `trials`, com una cerca."""
    study = opened(
        store, "fake", searcher, seed, X.columns, BUILT, FINGERPRINTS["matrices"]
    )
    while len(study.completed()) < trials:
        trial, drawn = _asked(study, searcher, "fake")
        numbers, score, stop = _tried(searcher, "fake", drawn, X, y, parts, seed)
        told(trial, numbers, score, stop, FINGERPRINTS)
    return study


def _raw(store, seed=0):
    """Torna el study de `fake` a `seed`, com el veu Optuna, de `store`."""
    return optuna.load_study(
        study_name=f"fake_seed_{seed}", storage=f"sqlite:///{store}"
    )


def _values(store, seed=0):
    """Torna el valor dels trials acabats del study de `fake` a `seed`."""
    return [
        one.params["value"]
        for one in _raw(store, seed).trials
        if one.state == optuna.trial.TrialState.COMPLETE
    ]


def test_a_trial_sees_the_training_and_validation_days_and_no_test_day():
    """Un trial que veiés la prova en triaria els números."""
    X, y = _table()
    parts = split(0, PERIOD, DELETED, 1)
    seen = []
    _tried(_searcher({"value": tuple(range(8))}, seen), "fake", 3, X, y, parts, 0)
    ((train, validate),) = seen
    assert train.equals(parts.training) and validate.equals(parts.validation)
    assert not train.isin(parts.test).any() and not validate.isin(parts.test).any()


@pytest.mark.parametrize(
    "grid", [{"value": tuple(range(8))}, None], ids=["graella", "continu"]
)
def test_a_continued_search_does_not_repeat_its_trials(tmp_path, grid):
    X, y = _table()
    parts = split(0, PERIOD, DELETED, 1)
    searcher = _searcher(grid, [])
    _study(tmp_path / "study.db", searcher, X, y, parts, 0, 3)
    _study(tmp_path / "study.db", searcher, X, y, parts, 0, 6)
    values = _values(tmp_path / "study.db")
    assert len(values) == 6 and len(set(values)) == 6


def test_a_grid_with_more_trials_than_points_goes_on_and_draws_one_again(tmp_path):
    """La graella d'Optuna s'atura amb `study.stop`, que fora d'`optimize` falla."""
    X, y = _table()
    parts = split(0, PERIOD, DELETED, 1)
    searcher = _searcher({"value": (3, 1, 2)}, [])
    _study(tmp_path / "study.db", searcher, X, y, parts, 0, 5)
    values = _values(tmp_path / "study.db")
    assert len(values) == 5 and set(values) == {1, 2, 3}


def test_a_failed_grid_point_is_tried_again_when_the_search_is_continued(tmp_path):
    """La graella d'Optuna dona per fet un punt fallat, i en feia un altre dos cops."""
    X, y = _table()
    # A la seed 0, la graella esgotada torna a treure per atzar el punt fallat.
    parts = split(1, PERIOD, DELETED, 1)
    searcher = _searcher({"value": (3, 1, 2)}, [])
    store = tmp_path / "study.db"
    study = opened(
        store, "fake", searcher, 1, X.columns, BUILT, FINGERPRINTS["matrices"]
    )
    trial, _ = _asked(study, searcher, "fake")
    _abandoned(trial)
    # Obert dues vegades abans de continuar: el punt va a la cua una sola vegada.
    opened(store, "fake", searcher, 1, X.columns, BUILT, FINGERPRINTS["matrices"])
    _study(store, searcher, X, y, parts, 1, 3)
    assert sorted(_values(store, 1)) == [1, 2, 3]


def test_a_requeued_point_left_running_is_queued_again(tmp_path):
    """Un Ctrl+C deixava corrent el punt tornat a la cua, i no es tornava a fer."""
    X, y = _table()
    parts = split(1, PERIOD, DELETED, 1)
    searcher = _searcher({"value": (3, 1, 2)}, [])
    store = tmp_path / "study.db"
    study = opened(
        store, "fake", searcher, 1, X.columns, BUILT, FINGERPRINTS["matrices"]
    )
    trial, _ = _asked(study, searcher, "fake")
    _abandoned(trial)
    study = opened(
        store, "fake", searcher, 1, X.columns, BUILT, FINGERPRINTS["matrices"]
    )
    # El punt de la cua, demanat i deixat corrent, com després d'un Ctrl+C.
    _asked(study, searcher, "fake")
    _study(store, searcher, X, y, parts, 1, 3)
    assert sorted(_values(store, 1)) == [1, 2, 3]


def _studied(tmp_path, monkeypatch, X, y):
    """Torna el study d'una cerca de dos trials de `fake` a la seed 0, a l'assaig."""
    from epf.shared import paths

    monkeypatch.setattr(paths, "_SMOKE_OUTPUT", tmp_path)
    where = _folder(True, "WITH_PRICE", "fake")
    where.mkdir(parents=True)
    return _study(
        where / "seed_0.db",
        _searcher({"value": (3, 1, 2)}, []),
        X,
        y,
        split(0, PERIOD, DELETED, 1),
        0,
        2,
    )


def _continued(searcher, columns, matrices=FINGERPRINTS["matrices"]):
    """Torna a obrir el study de `fake` a la seed 0 amb el que es cerca ara."""
    return opened(
        _folder(True, "WITH_PRICE", "fake") / "seed_0.db",
        "fake",
        searcher,
        0,
        columns,
        BUILT,
        matrices,
    )


def test_a_search_made_on_other_columns_is_not_continued(tmp_path, monkeypatch):
    X, y = _table()
    _studied(tmp_path, monkeypatch, X, y)
    with pytest.raises(Refusal, match="sobre altres files"):
        _continued(_searcher({"value": (3, 1, 2)}, []), X.assign(z=0.0).columns)


def test_a_search_made_with_another_PROJECT_SEED_is_not_continued(
    tmp_path, monkeypatch
):
    X, y = _table()
    _studied(tmp_path, monkeypatch, X, y)
    monkeypatch.setattr("epf.run.searches.PROJECT_SEED", 1)
    with pytest.raises(Refusal, match="amb una altra PROJECT_SEED"):
        _continued(_searcher({"value": (3, 1, 2)}, []), X.columns)


def test_a_search_made_on_another_deal_is_not_continued(tmp_path, monkeypatch):
    """Les setmanes d'una seed canvien amb una altra derivació o una altra NumPy."""
    from epf.run.shared.partition import split as split_module

    X, y = _table()
    _studied(tmp_path, monkeypatch, X, y)
    real = split_module.seeded
    # Una altra partició de la mateixa seed, i la mateixa `PROJECT_SEED`.
    monkeypatch.setattr(
        split_module,
        "seeded",
        lambda label, *parts: real(label, *parts, *([1] if label == "split" else [])),
    )
    with pytest.raises(Refusal, match="sobre altres files"):
        _continued(_searcher({"value": (3, 1, 2)}, []), X.columns)


def test_a_search_made_on_other_matrices_is_not_continued(tmp_path, monkeypatch):
    """Uns trials puntuats sobre unes altres dades es compararien amb els d'ara."""
    X, y = _table()
    _studied(tmp_path, monkeypatch, X, y)
    with pytest.raises(Refusal, match="sobre unes altres matrius"):
        _continued(_searcher({"value": (3, 1, 2)}, []), X.columns, "unes altres")


def test_a_search_made_on_another_space_or_fixed_numbers_is_not_continued(
    tmp_path, monkeypatch
):
    """Uns trials d'un altre espai o d'altres números no es comparen amb els d'ara."""
    X, y = _table()
    _studied(tmp_path, monkeypatch, X, y)
    searcher = _searcher({"value": (3, 1, 2)}, [])._asdict()
    for change, why in (
        ({"space": {"value": (3, 1, 2, 4)}}, "sobre un altre espai"),
        ({"fixed": {"patience": 2}}, "amb uns altres números fixos"),
    ):
        with pytest.raises(Refusal, match=why):
            _continued(Searcher(**searcher | change), X.columns)


@pytest.mark.parametrize("score", [math.nan, math.inf, -math.inf])
def test_a_trial_without_a_finite_score_diverges_and_keeps_its_matrices(
    tmp_path, score
):
    """Optuna acceptava un infinit, i el classificava; i un trial que divergeix compta.

    Comptat, un trial fet sobre unes altres dades no pot continuar el study.
    """
    X, y = _table()
    searcher = _searcher({"value": (3, 1, 2)}, [])
    store = tmp_path / "seed_0.db"
    study = opened(
        store, "fake", searcher, 0, X.columns, BUILT, FINGERPRINTS["matrices"]
    )
    trial, drawn = _asked(study, searcher, "fake")
    assert told(trial, {"value": drawn}, score, {}, FINGERPRINTS)
    assert [one.state.name for one in _raw(store).trials] == ["FAIL"]
    with pytest.raises(Refusal, match="sobre unes altres matrius"):
        opened(store, "fake", searcher, 0, X.columns, BUILT, "unes altres")


def test_a_seed_fits_the_best_of_its_search_and_the_date_probe_the_best_alone(
    tmp_path,
):
    """La sonda de datació en guarda la millor: amb més, no seria la sonda que diu."""
    from epf.run.searches import record

    X, y = _table()
    study = _study(
        tmp_path / "seed_0.db",
        _searcher({"value": (4, 1, 3, 2)}, []),
        X,
        y,
        split(0, PERIOD, DELETED, 1),
        0,
        4,
    )
    found = record(study, "fake", 0, True)
    best = _configurations(found, 2)
    assert [one["rank"] for one in best] == [0, 1]
    assert [one["numbers"]["value"] for one in best] == [1, 2]
    assert all(one["trials"] == 4 for one in best)
    assert [one["numbers"]["value"] for one in _configurations(found, 1)] == [1]


def test_a_family_never_searched_fits_once_with_no_numbers():
    assert _configurations(None, 0) == [{"rank": 0}]


def test_each_family_searches_its_own_trials_unless_a_number_caps_them():
    """Cinquanta trials de cada família deixaven les graelles a mitges."""
    from epf.run import (
        _trials,
        dnn_search as dnn,
        elastic_net_search as elastic_net,
        lightgbm_search as lightgbm,
    )

    searchers = (lightgbm.SEARCH, elastic_net.SEARCH, dnn.SEARCH)
    assert [_trials(one, None) for one in searchers] == [288, 150, 100]
    assert [_trials(one, 2) for one in searchers] == [2, 2, 2]


def test_a_space_is_sampled_by_tpe(tmp_path):
    X, _ = _table()
    study = opened(
        tmp_path / "seed_0.db",
        "fake",
        _searcher(None, []),
        0,
        X.columns,
        BUILT,
        FINGERPRINTS["matrices"],
    )
    assert isinstance(study.sampler, optuna.samplers.TPESampler)


def test_a_seed_keeps_its_best_distinct_configurations_past_a_twin():
    """Dues configuracions que puntuen igual eren un sol model guardat dues vegades."""
    found = {
        "trials": 4,
        "ranked": [
            {"numbers": {"value": value}, "score": score, "trial": trial}
            for trial, (value, score) in enumerate(
                [(200, 1.0), (900, 1.0), (30, 2.0), (10, 3.0)]
            )
        ],
    }
    kept = _configurations(found, 3)
    assert [one["numbers"]["value"] for one in kept] == [200, 30, 10]
    assert [one["rank"] for one in kept] == [0, 1, 2]


def test_a_wave_told_in_any_order_gives_the_same_next_wave(tmp_path):
    """TPE tria a partir dels trials tornats, i no de l'ordre en què han tornat."""
    X, y = _table()
    searcher = _searcher(None, [])
    waves = []
    for name, order in (("first", slice(None)), ("reversed", slice(None, None, -1))):
        study = _study(
            tmp_path / f"{name}.db", searcher, X, y, split(0, PERIOD, DELETED, 1), 0, 10
        )
        wave = [_asked(study, searcher, "fake") for _ in range(5)]
        for trial, drawn in wave[order]:
            told(trial, {"value": drawn}, drawn, {}, FINGERPRINTS)
        waves.append([_asked(study, searcher, "fake")[1] for _ in range(5)])
    assert waves[0] == waves[1]


def test_a_copy_holds_every_trial_and_is_not_taken_again(tmp_path):
    """El pla de la sonda de datació ve després del de l'arbre, a la mateixa seed."""
    from epf.shared.whole_files import partial_file
    from epf.run.study_copy import copied

    X, y = _table()
    parts = split(0, PERIOD, DELETED, 1)
    searcher = _searcher({"value": tuple(range(8))}, [])
    store, path = tmp_path / "study.db", tmp_path / "run" / "study.db"
    _study(store, searcher, X, y, parts, 0, 3)
    copied(store, path)
    _study(store, searcher, X, y, parts, 0, 5)
    copied(store, path)
    found = [
        [(one.number, one.state, one.params, one.value) for one in study.trials]
        for study in (_raw(store), _raw(path))
    ]
    assert len(found[1]) == 3 and found[1] == found[0][:3]
    assert not partial_file.partial(path).exists()
