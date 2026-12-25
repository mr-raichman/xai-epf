import pytest

from xai_epf import parameters, run
from xai_epf.shared import seeded


def test_a_run_s_values_hold_no_smoke_variant():
    """A smoke variant reached the record of each pass, a measurement one too."""
    for smoke in (False, *parameters._SMOKES):
        assert not [
            name
            for name in parameters.chosen(smoke, run._READ)
            if name.startswith("SMOKE")
        ]


@pytest.mark.parametrize("name", ["DEVELOPMENT", "THREADS"])
def test_a_variant_changing_a_value_no_command_reads_is_refused(monkeypatch, name):
    """A variant changed `THREADS` in the processes, not in the tree or the studies."""
    from xai_epf import Refusal

    monkeypatch.setitem(parameters._SMOKES, "SMOKE_9", {"SEEDS": (0,), name: ()})
    with pytest.raises(Refusal, match=f"SMOKE_9 changes {name}, which no command"):
        parameters.chosen("SMOKE_9", run._READ)


def test_a_seed_is_the_same_in_a_fresh_interpreter_whatever_its_hash_seed():
    """A text's `hash` changes from one process to another, and with it the seed."""
    import os
    import subprocess
    import sys

    code = (
        "from xai_epf.shared.seeded import seeded; "
        "print(seeded('sampler', 'dnn', 3, 7))"
    )
    found = {
        subprocess.run(
            [sys.executable, "-c", code],
            env=os.environ | {"PYTHONHASHSEED": str(hash_seed)},
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        for hash_seed in (1, 2)
    }
    assert found == {str(seeded.seeded("sampler", "dnn", 3, 7))}


def test_another_label_part_or_project_seed_gives_another_seed(monkeypatch):
    # One more part that is worth zero too: `SeedSequence` fills a short list with
    # zeros, and in it the two give the same seed.
    first = seeded.seeded("fit", 3)
    others = [
        seeded.seeded("split", 3),
        seeded.seeded("fit", 4),
        seeded.seeded("fit", 3, 0),
    ]
    monkeypatch.setattr(parameters, "PROJECT_SEED", 1)
    others.append(seeded.seeded("fit", 3))
    assert first not in others and len(set(others)) == len(others)


def test_every_seed_fits_in_32_bits():
    """Keras passes a fit's seed to `numpy.random.seed`, which wants it under 2^32."""
    assert all(0 <= seeded.seeded("fit", seed) < 2**32 for seed in range(1000))
