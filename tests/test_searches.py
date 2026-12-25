import datetime
import math
import types

import optuna
import pandas as pd
import pytest

from xai_epf import Refusal
from xai_epf.run.searches import opened, told
from xai_epf.run.shared.partition.split import split
from xai_epf.run.searcher import Searcher
from xai_epf.shared.information_sets.resolved_set import resolved
from xai_epf.run import _abandoned, _asked, _configurations, _folder, _tried

# A short period of whole weeks, from Tuesday to Monday, with one deleted week.
PERIOD = (datetime.date(2019, 1, 1), datetime.date(2019, 7, 29))
DELETED = tuple(pd.date_range("2019-04-30", "2019-05-06", freq="D").date)

# The matrices of a search, of which the studies read the deleted days and the
# information set.
BUILT = types.SimpleNamespace(deleted=DELETED, information=resolved("WITH_PRICE"))

# The fingerprints that each trial saves.
FINGERPRINTS = {
    "code": "code",
    "dataset": "dataset",
    "matrices": "matrices",
    "environment": "libraries",
}


def _table():
    """Return `(X, y)` of `PERIOD`: a column that counts the days, and a zero price."""
    import numpy as np

    days = pd.date_range(*PERIOD, freq="D")
    return (
        pd.DataFrame({"x": np.arange(len(days), dtype=float)}, index=days),
        pd.Series(np.zeros(len(days)), index=days),
    )


def _searcher(grid, seen):
    """Return a searcher like the `*_search.py` of a model, which fits nothing.

    It saves in `seen` the days each trial sees, and the score is the proposed value.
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
    """Make in this process the trials left up to `trials`, as a search does."""
    study = opened(
        store, "fake", searcher, seed, X.columns, BUILT, FINGERPRINTS["matrices"]
    )
    while len(study.completed()) < trials:
        trial, drawn = _asked(study, searcher, "fake")
        numbers, score, stop = _tried(searcher, "fake", drawn, X, y, parts, seed)
        told(trial, numbers, score, stop, FINGERPRINTS)
    return study


def _raw(store, seed=0):
    """Return the study of `fake` at `seed`, as Optuna sees it, from `store`."""
    return optuna.load_study(
        study_name=f"fake_seed_{seed}", storage=f"sqlite:///{store}"
    )


def _values(store, seed=0):
    """Return the value of the finished trials of the study of `fake` at `seed`."""
    return [
        one.params["value"]
        for one in _raw(store, seed).trials
        if one.state == optuna.trial.TrialState.COMPLETE
    ]


def test_a_trial_sees_the_training_and_validation_days_and_no_test_day():
    """A trial that saw the test would choose the numbers by it."""
    X, y = _table()
    parts = split(0, PERIOD, DELETED, 1)
    seen = []
    _tried(_searcher({"value": tuple(range(8))}, seen), "fake", 3, X, y, parts, 0)
    ((train, validate),) = seen
    assert train.equals(parts.training) and validate.equals(parts.validation)
    assert not train.isin(parts.test).any() and not validate.isin(parts.test).any()


@pytest.mark.parametrize(
    "grid", [{"value": tuple(range(8))}, None], ids=["grid", "continuous"]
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
    """Optuna's grid stops with `study.stop`, which fails outside `optimize`."""
    X, y = _table()
    parts = split(0, PERIOD, DELETED, 1)
    searcher = _searcher({"value": (3, 1, 2)}, [])
    _study(tmp_path / "study.db", searcher, X, y, parts, 0, 5)
    values = _values(tmp_path / "study.db")
    assert len(values) == 5 and set(values) == {1, 2, 3}


def test_a_failed_grid_point_is_tried_again_when_the_search_is_continued(tmp_path):
    """Optuna's grid takes a failed point for done, and made another one twice."""
    X, y = _table()
    # At seed 0, the exhausted grid draws the failed point again at random.
    parts = split(1, PERIOD, DELETED, 1)
    searcher = _searcher({"value": (3, 1, 2)}, [])
    store = tmp_path / "study.db"
    study = opened(
        store, "fake", searcher, 1, X.columns, BUILT, FINGERPRINTS["matrices"]
    )
    trial, _ = _asked(study, searcher, "fake")
    _abandoned(trial)
    # Opened twice before continuing: the point goes to the queue only once.
    opened(store, "fake", searcher, 1, X.columns, BUILT, FINGERPRINTS["matrices"])
    _study(store, searcher, X, y, parts, 1, 3)
    assert sorted(_values(store, 1)) == [1, 2, 3]


def test_a_requeued_point_left_running_is_queued_again(tmp_path):
    """A Ctrl+C left the point back in the queue running, and it was not made again."""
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
    # The point of the queue, requested and left running, as after a Ctrl+C.
    _asked(study, searcher, "fake")
    _study(store, searcher, X, y, parts, 1, 3)
    assert sorted(_values(store, 1)) == [1, 2, 3]


def _studied(tmp_path, monkeypatch, X, y):
    """Return the study of a search of two trials of `fake` at seed 0, in the smoke."""
    from xai_epf.shared import paths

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
    """Open again the study of `fake` at seed 0 with what is searched now."""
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
    with pytest.raises(Refusal, match="on other rows"):
        _continued(_searcher({"value": (3, 1, 2)}, []), X.assign(z=0.0).columns)


def test_a_search_made_with_another_PROJECT_SEED_is_not_continued(
    tmp_path, monkeypatch
):
    X, y = _table()
    _studied(tmp_path, monkeypatch, X, y)
    monkeypatch.setattr("xai_epf.run.searches.PROJECT_SEED", 1)
    with pytest.raises(Refusal, match="with another PROJECT_SEED"):
        _continued(_searcher({"value": (3, 1, 2)}, []), X.columns)


def test_a_search_made_on_another_deal_is_not_continued(tmp_path, monkeypatch):
    """The weeks of a seed change with another derivation or another NumPy."""
    from xai_epf.run.shared.partition import split as split_module

    X, y = _table()
    _studied(tmp_path, monkeypatch, X, y)
    real = split_module.seeded
    # Another partition of the same seed, and the same `PROJECT_SEED`.
    monkeypatch.setattr(
        split_module,
        "seeded",
        lambda label, *parts: real(label, *parts, *([1] if label == "split" else [])),
    )
    with pytest.raises(Refusal, match="on other rows"):
        _continued(_searcher({"value": (3, 1, 2)}, []), X.columns)


def test_a_search_made_on_other_matrices_is_not_continued(tmp_path, monkeypatch):
    """Trials scored on other data would be compared with those of now."""
    X, y = _table()
    _studied(tmp_path, monkeypatch, X, y)
    with pytest.raises(Refusal, match="on other matrices"):
        _continued(_searcher({"value": (3, 1, 2)}, []), X.columns, "others")


def test_a_search_made_on_another_space_or_fixed_numbers_is_not_continued(
    tmp_path, monkeypatch
):
    """Trials of another space or other numbers are not compared with those of now."""
    X, y = _table()
    _studied(tmp_path, monkeypatch, X, y)
    searcher = _searcher({"value": (3, 1, 2)}, [])._asdict()
    for change, why in (
        ({"space": {"value": (3, 1, 2, 4)}}, "on another space"),
        ({"fixed": {"patience": 2}}, "with other fixed numbers"),
    ):
        with pytest.raises(Refusal, match=why):
            _continued(Searcher(**searcher | change), X.columns)


@pytest.mark.parametrize("score", [math.nan, math.inf, -math.inf])
def test_a_trial_without_a_finite_score_diverges_and_keeps_its_matrices(
    tmp_path, score
):
    """Optuna accepted an infinity, and ranked it; and a trial that diverges counts.

    Counted, a trial made on other data cannot continue the study.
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
    with pytest.raises(Refusal, match="on other matrices"):
        opened(store, "fake", searcher, 0, X.columns, BUILT, "others")


def test_a_seed_fits_the_best_of_its_search_and_the_date_probe_the_best_alone(
    tmp_path,
):
    """The date probe keeps its best: with more, it would not be the probe it says."""
    from xai_epf.run.searches import record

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
    """Fifty trials of each family left the grids half done."""
    from xai_epf.run import (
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
    """Two configurations that score the same were a single model kept twice."""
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
    """TPE chooses from the returned trials, and not from the order they returned in."""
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
    """The plan of the date probe comes after that of the tree, at the same seed."""
    from xai_epf.shared.whole_files import partial_file
    from xai_epf.run.study_copy import copied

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
