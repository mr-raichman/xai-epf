"""The act."""

from pathlib import Path


def step(state: Path) -> None:
    from tests.smoke import held

    (held.lean_pass(state) / "elastic_net" / "seed_11_1.npz").unlink()
