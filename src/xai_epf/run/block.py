"""The block of a pass: how far each family has got, on the standard error.

In a terminal it is written again in its place as the pass advances; outside one, only
what finishes and what fails is said, a line each.
"""

from collections.abc import Mapping, Sequence

from xai_epf.outside import sys

# The end of a cut line.
_MORE = "..."

# Each process that does a unit of a family, on its line.
_WORKER = "·"

# The units of a seed, in the order of their columns: the trials of its search and its
# fits.
_KINDS = ("trial", "fit")


def _cut(line: str, columns: int) -> str:
    """Return the first row of `line` cut at `columns` columns.

    If it takes anything out, it ends with `_MORE`. With 0 columns, which is how a
    terminal that does not say its width answers, it does not cut it for length.
    """
    first, newline, _ = line.partition("\n")
    # A column of margin: some terminals break the line that reaches it.
    room = columns - 1 if columns else len(first) + len(_MORE)
    if len(first) <= room and not newline:
        return first
    return first[: max(room - len(_MORE), 0)] + _MORE


def _word(word: str, total: int) -> str:
    """Return `word` in singular for a single unit, and in plural for the rest."""
    return word if total == 1 else f"{word}s"


def _tally(done: int, total: int, word: str, digits: int = 0) -> str:
    """Return `3/10 seeds`, with the digits of each number at `digits`."""
    return f"{done:>{digits}}/{total:<{digits}} {_word(word, total)}"


def aligned(
    columns: Mapping[str, Sequence[tuple[int, int, str] | None]],
) -> dict[str, str]:
    """Return the line of counts of each family, aligned with the others, by the name.

    `columns` gives of each family, in order, the count of its seeds and that of each
    kind of `_KINDS`, `(done, total, word)`, or `None` that of a kind it does not do:
    `floor  2/2 seeds    2/2 fits`.
    """
    width = max(len(family) for family in columns)
    # Each column some family has.
    shown = [
        _column(counts) for counts in zip(*columns.values(), strict=True) if any(counts)
    ]
    return {
        family: f"{family:<{width}}  {'    '.join(texts)}".rstrip()
        for family, texts in zip(columns, zip(*shown, strict=True), strict=True)
    }


def _column(counts: Sequence[tuple[int, int, str] | None]) -> list[str]:
    """Return the text of each count of a column, all as wide and their digits aligned.

    The text of a count that is `None` is blank.
    """
    digits = max(len(str(count[1])) for count in counts if count)
    texts = [_tally(*count, digits) if count else "" for count in counts]
    width = max(map(len, texts))
    return [f"{text:<{width}}" for text in texts]


def make_block(
    title: str, planned: dict[str, dict[int, dict[str, tuple[int, int]]]]
) -> "Block":
    """Return the block of a pass, written from here, as `Block` takes them."""
    return Block(title, planned)


class Block:
    """The block of a pass, which writes to stderr.

    `title` goes on the first line, and below it, each seed that fails, whole; the block
    that is written again is the families' lines. `planned` are the seeds of each
    family, each with a pair `(units, done)` per kind of `_KINDS`, without what the
    family does not do: the trials of a family that is searched, the fits of one that is
    fitted. `failed` are the failed seeds, `(family, seed)`, in the order in which they
    failed.
    """

    def __init__(
        self, title: str, planned: dict[str, dict[int, dict[str, tuple[int, int]]]]
    ) -> None:
        from xai_epf.shared.terminal import live

        self.title = title
        self.units = {
            family: {
                seed: {kind: units for kind, (units, _) in kinds.items()}
                for seed, kinds in seeds.items()
            }
            for family, seeds in planned.items()
        }
        self.done = {
            family: {
                seed: {kind: done for kind, (_, done) in kinds.items()}
                for seed, kinds in seeds.items()
            }
            for family, seeds in planned.items()
        }
        self.working = dict.fromkeys(planned, 0)
        self.failed: list[tuple[str, int]] = []
        self.live = live()
        self.shown = 0
        sys.write(f"{title}\n\n")
        self._draw()

    def start(self, family: str) -> None:
        """Count a process that begins a unit of a family."""
        self.working[family] += 1
        self._draw()

    def advance(self, family: str, seed: int, kind: str) -> None:
        """Count a finished unit of a seed, and the seed when it is its last.

        `kind` is the unit's kind, from `_KINDS`. Outside a terminal, only the finished
        seed is seen.
        """
        self.working[family] -= 1
        self.done[family][seed][kind] += 1
        self._draw()
        last = kind == self._last(family, seed) and self._finished(family, seed)
        if last and not self.live:
            sys.write(f"{family}: {self._count(family)}\n")

    def plan(self, family: str, seed: int, units: int) -> None:
        """Put a seed's fits when its plan is made, `units`."""
        self.units[family][seed]["fit"] = units
        self._draw()

    def fail(self, family: str, seed: int, message: str) -> None:
        """Count a failed unit and, the first time, the seed and its message.

        The units of the seed that were already being done can fail too.
        """
        self.working[family] -= 1
        self.stop(family, seed, message)

    def stop(self, family: str, seed: int, message: str) -> None:
        """Count a failed seed, the first time, with its message."""
        if not self.stopped(family, seed):
            self.failed.append((family, seed))
            # Above the families, and no longer written again: it can take as many rows
            # there as it needs.
            line = f"error: {family} seed {seed} failed: {message}\n"
            sys.write(self._erased() + line)
            self.shown = 0
        self._draw()

    def stopped(self, family: str, seed: int) -> bool:
        """Say whether a seed has failed, and no other unit of it is to be done."""
        return (family, seed) in self.failed

    def close(self) -> None:
        """Leave the final state, with the lines whole in a terminal.

        No process does anything in it: either they have finished, or a Ctrl+C has
        stopped them.
        """
        self.working = dict.fromkeys(self.working, 0)
        if self.live:
            # Whole, as they are not written again.
            self._put(self._lines())

    def _last(self, family: str, seed: int) -> str:
        """Return the kind of the unit a seed ends with.

        They are the fits, and the trials of a family that is searched only for another.
        """
        return "fit" if "fit" in self.units[family][seed] else "trial"

    def _finished(self, family: str, seed: int) -> bool:
        last = self._last(family, seed)
        return self.done[family][seed][last] >= self.units[family][seed][last]

    def _columns(self, family: str) -> list[tuple[int, int, str] | None]:
        """Return the count of a family's seeds and that of each kind of `_KINDS`.

        Each one is `(done, total, word)`, and that of a kind the family does not do,
        `None`.
        """
        seeds = self.units[family]
        finished = sum(self._finished(family, seed) for seed in seeds)
        return [
            (finished, len(seeds), "seed"),
            *(self._made(family, kind) for kind in _KINDS),
        ]

    def _made(self, family: str, kind: str) -> tuple[int, int, str] | None:
        """Return the count of a family's units of a kind, as `_columns` says."""
        seeds = self.units[family]
        if not any(kind in units for units in seeds.values()):
            return None
        done = sum(self.done[family][seed][kind] for seed in seeds)
        return done, sum(units[kind] for units in seeds.values()), kind

    def _count(self, family: str) -> str:
        """Return `3/10 seeds    212/500 trials    3/10 fits` of a family."""
        return "    ".join(
            _tally(*column) for column in self._columns(family) if column
        )

    def _lines(self) -> list[str]:
        counts = aligned({family: self._columns(family) for family in self.units})
        # The lines are not the same width.
        longest = max(len(count) for count in counts.values())
        # Apart from the failures above.
        return ([""] if self.failed else []) + [
            self._line(family, count, longest) for family, count in counts.items()
        ]

    def _line(self, family: str, count: str, longest: int) -> str:
        """Return the line of a family: its count, who works on it and what failed.

        The processes stand in one column, past the `longest` count.
        """
        working = _WORKER * self.working[family]
        line = f"{count:<{longest}}    {working}" if working else count
        failed = sum(one == family for one, _ in self.failed)
        return f"{line}, {failed} failed" if failed else line

    def _draw(self) -> None:
        """Write the block again in its place, each line cut at one row.

        Outside a terminal it writes nothing.
        """
        from xai_epf.outside import os

        if not self.live:
            return
        # A line that broke into two rows would make the cursor go up too little, and a
        # block taller than the screen cannot be written again.
        columns = sys.stderr_measured(os.terminal_columns)
        self._put([_cut(line, columns) for line in self._lines()])

    def _put(self, lines: list[str]) -> None:
        """Write `lines` in the place of the written block."""
        sys.write(self._erased() + "\n".join(lines) + "\n")
        self.shown = len(lines)

    def _erased(self) -> str:
        """Return what raises the cursor to the written block's start and erases it."""
        from xai_epf.shared.terminal import ERASE_BELOW, UP

        return UP.format(self.shown) + "\r" + ERASE_BELOW if self.shown else ""
