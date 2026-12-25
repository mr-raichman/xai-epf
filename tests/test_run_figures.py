import datetime
import types

import pytest

from xai_epf import Refusal, cli
from xai_epf.shared import figures, tables

MINUTE = datetime.datetime(2026, 10, 22, 14, 30)


@pytest.fixture
def kinds(tmp_path, monkeypatch):
    """Put the passes in `tmp_path`, and return those that are drawn."""
    from xai_epf.shared import paths

    monkeypatch.setattr(paths, "_OUTPUT", tmp_path / "output")
    monkeypatch.setattr(paths, "_SMOKE_OUTPUT", tmp_path / "smoke_output")
    drawn = []
    monkeypatch.setattr(figures, "draw", drawn.append)
    return drawn


def test_each_kind_draws_its_own_run(kinds):
    """A pass of the other kind would look like the one that was asked for."""
    from xai_epf.shared import pass_names

    for smoke in (False, True):
        pass_names.next_run(smoke, "WITH_PRICE", MINUTE).mkdir(parents=True)
    for smoke in (False, True):
        cli._do_figures(types.SimpleNamespace(smoke=smoke, set_name="WITH_PRICE"))
    assert kinds == [
        pass_names.next_run(smoke, "WITH_PRICE", MINUTE) for smoke in (False, True)
    ]


def test_no_run_is_refused(kinds):
    with pytest.raises(Refusal, match="^no measurement pass in "):
        cli._do_figures(types.SimpleNamespace(smoke=False, set_name="WITH_PRICE"))
    assert not kinds


def _family(where, name, saved):
    """Save in `where` a family of two seeds, with the files of those of `saved`."""
    import numpy as np

    from xai_epf.shared.family_folders import family_files
    from xai_epf.outside import json

    folder = where / name
    json.write(
        folder / family_files.FAMILY_RECORD,
        {
            "configurations": {"0": [{"rank": 0}], "1": [{"rank": 0}]},
            "settings": {"SEEDS": [0, 1]},
            "seconds": {str(seed): {"0": 0.0} for seed in saved},
        },
    )
    for seed in saved:
        np.savez(
            folder / family_files.MODEL.format(seed=seed, rank=0), predicted=np.zeros(1)
        )


def test_a_run_is_drawn_without_its_incomplete_family(tmp_path, monkeypatch):
    """A half-done family entered the figures as if it were whole."""
    drawn = []
    monkeypatch.setattr(
        figures,
        "_drawn",
        lambda where, numbers, complete, colours: drawn.append(complete),
    )
    monkeypatch.setattr(tables, "write", lambda where: None)
    _family(tmp_path, "naive_similar_day", saved=(0, 1))
    _family(tmp_path, "naive_previous_day", saved=(0,))
    figures.draw(tmp_path)
    assert drawn == [["naive_similar_day"]]


def test_a_folder_of_no_family_is_left_out_of_the_figures(tmp_path, monkeypatch):
    """The measurement pass has the DDNNs' folders, which the code no longer has."""
    drawn = []
    monkeypatch.setattr(
        figures,
        "_drawn",
        lambda where, numbers, complete, colours: drawn.append(complete),
    )
    monkeypatch.setattr(tables, "write", lambda where: None)
    _family(tmp_path, "ddnn_jsu", saved=(0, 1))
    _family(tmp_path, "naive_similar_day", saved=(0, 1))
    figures.draw(tmp_path)
    assert drawn == [["naive_similar_day"]]


def test_a_run_with_no_complete_family_is_refused(tmp_path):
    _family(tmp_path, "naive_previous_day", saved=(0,))
    with pytest.raises(Refusal, match="has no complete family$"):
        figures.draw(tmp_path)
