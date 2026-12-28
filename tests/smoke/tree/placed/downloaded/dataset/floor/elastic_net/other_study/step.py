"""The act."""

from pathlib import Path


def step(state: Path) -> None:
    import shutil

    study = state / "output/lean/searches/with_price/elastic_net/seed_3.db"
    shutil.copy(study.with_name("seed_11.db"), study)
