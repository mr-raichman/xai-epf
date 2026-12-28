"""The act."""

from pathlib import Path


def step(state: Path) -> None:
    (state / "output/lean/searches/with_price/elastic_net/seed_3.db").unlink()
