"""The act."""

from pathlib import Path


def step(state: Path) -> None:
    [model] = state.glob("output/lean/passes/with_price/*/floor/seed_11_0.npz")
    model.unlink()
