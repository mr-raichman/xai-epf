def _family(where, family, fits, **fields):
    """Save in the pass `where` a complete family, its models of `fits`.

    Each fitted model, by `(seed, configuration)`, carries its R² and its MAE; the
    record, `fields` too.
    """
    import numpy as np

    from xai_epf.shared.family_folders import family_files
    from xai_epf.outside import json

    seeds = sorted({seed for seed, _ in fits})
    json.write(
        where / family / family_files.FAMILY_RECORD,
        {
            "configurations": {
                str(seed): [{"rank": rank} for one, rank in fits if one == seed]
                for seed in seeds
            },
            "settings": {"SEEDS": seeds},
            "seconds": {
                str(seed): {str(rank): 0.0 for one, rank in fits if one == seed}
                for seed in seeds
            },
            **fields,
        },
    )
    for (seed, rank), (r2, mae) in fits.items():
        np.savez(
            where / family / family_files.MODEL.format(seed=seed, rank=rank),
            r2=np.float64(r2),
            mae=np.float64(mae),
        )


def test_the_numbers_go_by_measure_and_family_their_keys_integers(tmp_path):
    """pandas writes a column of integers with some empty cell as decimals."""
    from xai_epf.shared.shared import number_files
    from xai_epf.shared import tables

    # Saved in another order than that of the file.
    _family(
        tmp_path,
        "naive_previous_week",
        {(1, 0): (0.125, 16.0), (0, 0): (0.0, 20.0)},
        denominator="main",
    )
    _family(tmp_path, "floor", {(0, 0): (0.25, 30.0)})
    _family(
        tmp_path,
        "lightgbm",
        {(1, 0): (0.75, 9.0), (0, 1): (0.25, 12.0), (0, 0): (0.5, 10.0)},
    )
    tables.write(tmp_path, main_only=True)
    lines = (
        (tmp_path / number_files.PART_I_MAIN).read_text(encoding="utf-8").splitlines()
    )
    assert lines[0] == ",".join(tables._COLUMNS)
    assert [line for line in lines if line.startswith("r2,")] == [
        "r2,lightgbm,,0,0,,,,0.5,sense unitats",
        "r2,lightgbm,,0,1,,,,0.25,sense unitats",
        "r2,lightgbm,,1,0,,,,0.75,sense unitats",
        "r2,floor,,0,0,,,,0.25,sense unitats",
        "r2,naive_previous_week,,0,0,,,,0.0,sense unitats",
        "r2,naive_previous_week,,1,0,,,,0.125,sense unitats",
    ]
    assert "rmae,lightgbm,naive_previous_week,1,0,,,,0.5625,sense unitats" in lines
    assert "mae_mean,naive_previous_week,,,0,,,,18.0,EUR/MWh" in lines
    # A single seed has no deviation.
    assert "mae_std,floor,,,0,,,,,EUR/MWh" in lines
