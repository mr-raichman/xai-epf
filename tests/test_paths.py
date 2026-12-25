def test_a_new_run_is_named_by_its_set_and_day_and_listed_with_its_kind_and_set_alone(
    tmp_path, monkeypatch
):
    """A wrong name would not fail: it would make another pass continue."""
    import datetime

    from xai_epf.shared import pass_names, paths

    monkeypatch.setattr(paths, "_OUTPUT", tmp_path / "output")
    monkeypatch.setattr(paths, "_SMOKE_OUTPUT", tmp_path / "smoke_output")
    minute = datetime.datetime(2026, 10, 22, 14, 30, 59)
    for smoke in (False, True):
        for set_name in ("WITH_PRICE", "WITHOUT_PRICE"):
            pass_names.next_run(smoke, set_name, minute).mkdir(parents=True)
    # A folder of another name is not a pass.
    (paths.runs(False, "WITH_PRICE") / "baseline").mkdir()
    assert [path.name for path in pass_names.named_runs(False, "WITH_PRICE")] == [
        "with_price_22-10"
    ]
    assert [path.name for path in pass_names.named_runs(True, "WITHOUT_PRICE")] == [
        f"{pass_names._SMOKE_PREFIX}without_price_22-10"
    ]
    assert paths.runs(True, "WITHOUT_PRICE") == (
        tmp_path / "smoke_output" / "runs" / "without_price"
    )


def test_a_value_json_cannot_write_fails_and_is_not_silently_dropped():
    import json

    import pytest

    from xai_epf.shared import writable

    with pytest.raises(TypeError):
        json.dumps(writable.plain({"bad": object()}))
