"""What a state holds, found and changed as an act from outside would leave it."""

import json
from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager
from pathlib import Path
from typing import Any


def lean_pass(state: Path) -> Path:
    """Return the folder of the lean pass, begun the day a step is shown."""
    return state / "output/lean/passes/with_price/lean_with_price_01-01"


def write_record(state: Path, text: str) -> None:
    """Write a text where the record of the floor goes, in a pass that is not there."""
    path = lean_pass(state) / "floor" / "record.json"
    path.parent.mkdir(parents=True)
    path.write_text(text, encoding="utf-8")


def downloaded(state: Path, file: str) -> Path:
    """Return a downloaded file, named as `price_600/2020`."""
    return state / "downloads" / "fetched" / f"{file}.json"


def halve(file: Path) -> None:
    """Leave a file cut short."""
    content = file.read_bytes()
    file.write_bytes(content[: len(content) // 2])


def lengthen(file: Path) -> None:
    """Leave a file with an empty line more."""
    file.write_bytes(file.read_bytes() + b"\n")


def change_values(
    state: Path,
    files: str,
    change: Callable[[list[dict[str, Any]]], Iterable[dict[str, Any]]],
) -> None:
    """Change the values of each downloaded file a pattern names, `price_600/*`."""
    for path in sorted((state / "downloads" / "fetched").glob(f"{files}.json")):
        held = json.loads(path.read_bytes())
        held["indicator"]["values"] = list(change(held["indicator"]["values"]))
        written = json.dumps(held, ensure_ascii=False, separators=(",", ":"))
        path.write_text(written, encoding="utf-8")


@contextmanager
def record(file: Path) -> Generator[dict[str, Any]]:
    """Hand what a record holds, to be written again as the block leaves it."""
    held = json.loads(file.read_bytes())
    yield held
    file.write_text(json.dumps(held, indent=2) + "\n", encoding="utf-8")


def set_price(state: Path, rows: slice, price: str) -> None:
    """Make the dataset again with a price at some of its rows, one an hour."""
    import csv
    import hashlib

    table = state / "data" / "dataset.csv"
    with table.open(encoding="utf-8", newline="") as file:
        held = list(csv.DictReader(file))
    for row in held[rows]:
        row["price"] = price
    with table.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, held[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(held)
    with record(table.with_suffix(".json")) as told:
        told["dataset"] = hashlib.sha256(table.read_bytes()).hexdigest()
