"""The act."""

from pathlib import Path


def step(state: Path) -> None:
    from tests.smoke import held

    family = held.lean_pass(state) / "elastic_net"
    for model in family.glob("seed_11_*.npz"):
        model.unlink()
    with held.record(family / "record.json") as record:
        for name in ("configurations", "seconds"):
            del record[name]["11"]
