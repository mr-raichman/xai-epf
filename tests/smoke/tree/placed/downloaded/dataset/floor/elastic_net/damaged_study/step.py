"""The act."""

from pathlib import Path


def step(state: Path) -> None:
    study = state / "output/lean/searches/with_price/elastic_net/seed_3.db"
    content = bytearray(study.read_bytes())
    # Two of the pages SQLite writes it by.
    content[8192:16384] = bytes(8192)
    study.write_bytes(content)
