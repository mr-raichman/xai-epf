from xai_epf.shared.family_folders import completion, family_files
from xai_epf.outside import json


def test_every_family_has_its_train_and_a_searched_one_its_search():
    """A moved module leaves its old name in a branch that no linter reads."""
    from xai_epf.shared import families
    from xai_epf import run

    for family in families.EVERY:
        run._trainer(family)
    for family in ("dnn", "elastic_net", "lightgbm"):
        run._searcher_of(family)


def test_a_family_planned_for_some_seeds_alone_is_not_complete(tmp_path):
    """Planned seed by seed, a family with the plan of only one was taken for done."""
    path = tmp_path / family_files.FAMILY_RECORD
    for planned in ({"0": [{"rank": 0}]}, {"0": [{"rank": 0}], "1": [{"rank": 0}]}):
        json.write(
            path,
            {
                "settings": {"SEEDS": [0, 1]},
                "configurations": planned,
                "seconds": {seed: {"0": 0.0} for seed in planned},
            },
        )
        for seed in planned:
            (tmp_path / family_files.MODEL.format(seed=seed, rank=0)).touch()
        assert completion.complete(tmp_path) == (len(planned) == 2)


def test_a_fit_saved_without_its_seconds_is_made_again(tmp_path):
    """A Ctrl+C between the file of a fit and its seconds left it without a time."""
    json.write(
        tmp_path / family_files.FAMILY_RECORD,
        {
            "settings": {"SEEDS": [0]},
            "configurations": {"0": [{"rank": 0}, {"rank": 1}]},
            "seconds": {"0": {"0": 1.0}},
        },
    )
    for rank in (0, 1):
        (tmp_path / family_files.MODEL.format(seed=0, rank=rank)).touch()
    assert completion.missing(tmp_path) == {0: [{"rank": 1}]}
    assert not completion.complete(tmp_path)


def test_a_record_without_settings_is_not_complete(tmp_path):
    """A record from before `settings` stopped `xai-epf run` with a `KeyError`."""
    path = tmp_path / family_files.FAMILY_RECORD
    json.write(path, {"seeds": [0], "configurations": {"0": [{"rank": 0}]}})
    (tmp_path / family_files.MODEL.format(seed=0, rank=0)).touch()
    assert not completion.complete(tmp_path)
