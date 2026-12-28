"""The act, whose values `esios.py` makes."""

from pathlib import Path


def step(state: Path) -> None:
    import itertools

    from tests.smoke import held
    from tests.smoke.tree.placed.downloaded import esios

    years = range(esios.FIRST.year, esios.LAST.year + 1)
    for (folder, number), year in itertools.product(esios.FOLDERS.items(), years):
        file = held.downloaded(state, f"{folder}/{year}")
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(esios.answer(number, f"{year}-01-01", f"{year}-12-31"))
