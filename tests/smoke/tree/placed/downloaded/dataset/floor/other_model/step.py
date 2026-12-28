"""The act."""

from pathlib import Path


def step(state: Path) -> None:
    import numpy as np

    np.savez(
        state
        / "output/lean/passes/with_price/lean_with_price_01-01/floor/seed_3_0.npz",
        other=np.arange(4),
    )
