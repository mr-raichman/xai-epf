"""The act."""

from pathlib import Path


def step(state: Path) -> None:
    from tests.smoke import held

    held.halve(held.lean_pass(state) / "floor" / "seed_3_0.npz")
