"""The act."""

from pathlib import Path


def step(state: Path) -> None:
    passes = state / "output" / "lean" / "passes" / "with_price"
    for name in ("notes.txt", "one/notes.txt", "two/notes.txt", "two/more.txt"):
        file = passes / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("no pass\n", encoding="utf-8")
