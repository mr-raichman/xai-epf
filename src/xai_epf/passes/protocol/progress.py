"""How far each family has got, as a block of the terminal shows it.

In a terminal the block is written again in its place as the pass advances; outside one,
only the seeds that finish and those that fail are said, a line each.
"""

from collections.abc import Mapping, Sequence

from xai_epf import terminal

# How many seeds, or tasks of a kind, are done, of how many, and the word for one.
type Count = tuple[int, int, str]

# The end of a cut line.
_MORE = "..."

# Each process that does a task of a family, on its line.
_WORKER = "·"

# In the order of their columns.
_KINDS = ("trial", "fit")


def aligned(columns: Mapping[str, Sequence[Count | None]]) -> dict[str, str]:
    """Return lines as `floor  2/2 seeds    2/2 fits`, their columns aligned.

    A family's counts are of its seeds, then of each kind of task, `None` of one it does
    not do.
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


def _column(counts: Sequence[Count | None]) -> list[str]:
    digits = max(len(str(count[1])) for count in counts if count)
    texts = [_tally(*count, digits) if count else "" for count in counts]
    width = max(map(len, texts))
    return [f"{text:<{width}}" for text in texts]


def _tally(done: int, total: int, word: str, digits: int = 0) -> str:
    many = word if total == 1 else f"{word}s"
    return f"{done:>{digits}}/{total:<{digits}} {many}"


def _cut(line: str, columns: int) -> str:
    """Cut no length with 0 `columns`: a terminal that does not say its width."""
    first, newline, _ = line.partition("\n")
    # A column of margin: some terminals break the line that reaches it.
    room = columns - 1 if columns else len(first) + len(_MORE)
    if len(first) <= room and not newline:
        return first
    return first[: max(room - len(_MORE), 0)] + _MORE[:room]


class Progress:
    """`planned` has a pair `(tasks, done)` of each kind of task a seed has.

    A kind its family does not do is left out.
    """

    def __init__(
        self, title: str, planned: dict[str, dict[int, dict[str, tuple[int, int]]]]
    ) -> None:
        self.failed: list[tuple[str, int]] = []
        self._tasks = {
            family: {
                seed: {kind: tasks for kind, (tasks, _) in kinds.items()}
                for seed, kinds in seeds.items()
            }
            for family, seeds in planned.items()
        }
        self._done = {
            family: {
                seed: {kind: done for kind, (_, done) in kinds.items()}
                for seed, kinds in seeds.items()
            }
            for family, seeds in planned.items()
        }
        # How many processes are at a task of each family.
        self._working = dict.fromkeys(planned, 0)
        self._live = terminal.live()
        # The rows of the block as it stands written.
        self._shown = 0
        terminal.write(f"{title}\n\n")
        self._draw()

    def start(self, family: str) -> None:
        self._working[family] += 1
        self._draw()

    def advance(self, family: str, seed: int, kind: str) -> None:
        self._working[family] -= 1
        self._done[family][seed][kind] += 1
        self._draw()
        last = kind == self._last(family, seed) and self._finished(family, seed)
        if last and not self._live:
            counts = [_tally(*count) for count in self._counts(family) if count]
            terminal.write(f"{family}: {'    '.join(counts)}\n")

    def plan(self, family: str, seed: int, fits: int) -> None:
        self._tasks[family][seed]["fit"] = fits
        self._draw()

    def fail(self, family: str, seed: int, message: str) -> None:
        self._working[family] -= 1
        self.stop(family, seed, message)

    def stop(self, family: str, seed: int, message: str) -> None:
        """Count a seed once: its tasks under way can fail after it has."""
        from xai_epf.wording import error

        if not self.stopped(family, seed):
            self.failed.append((family, seed))
            # Above the families, and no longer written again: it can take as many rows
            # there as it needs.
            line = error(f"{family} seed {seed} failed: {message}")
            terminal.write(f"{self._erasing()}{line}\n")
            self._shown = 0
        self._draw()

    def stopped(self, family: str, seed: int) -> bool:
        return (family, seed) in self.failed

    def close(self) -> None:
        """Leave the lines whole, never written again, and no process at work."""
        self._working = dict.fromkeys(self._working, 0)
        if self._live:
            self._put(self._lines())

    def _last(self, family: str, seed: int) -> str:
        """Return `trial` of a family that is searched only for another."""
        return "fit" if "fit" in self._tasks[family][seed] else "trial"

    def _finished(self, family: str, seed: int) -> bool:
        last = self._last(family, seed)
        return self._done[family][seed][last] >= self._tasks[family][seed][last]

    def _counts(self, family: str) -> list[Count | None]:
        seeds = self._tasks[family]
        finished = sum(self._finished(family, seed) for seed in seeds)
        return [
            (finished, len(seeds), "seed"),
            *(self._count(family, kind) for kind in _KINDS),
        ]

    def _count(self, family: str, kind: str) -> Count | None:
        seeds = self._tasks[family]
        if not any(kind in tasks for tasks in seeds.values()):
            return None
        done = sum(self._done[family][seed][kind] for seed in seeds)
        return done, sum(tasks[kind] for tasks in seeds.values()), kind

    def _lines(self) -> list[str]:
        counts = aligned({family: self._counts(family) for family in self._tasks})
        # The lines are not the same width.
        longest = max(len(count) for count in counts.values())
        # Apart from the failures above.
        return ([""] if self.failed else []) + [
            self._line(family, count, longest) for family, count in counts.items()
        ]

    def _line(self, family: str, count: str, longest: int) -> str:
        working = _WORKER * self._working[family]
        line = f"{count:<{longest}}    {working}" if working else count
        failed = sum(one == family for one, _ in self.failed)
        return f"{line}, {failed} failed" if failed else line

    def _draw(self) -> None:
        if not self._live:
            return
        # A line that broke into two rows would make the cursor go up too little, and a
        # block taller than the screen cannot be written again.
        columns = terminal.columns()
        self._put([_cut(line, columns) for line in self._lines()])

    def _put(self, lines: list[str]) -> None:
        terminal.write(self._erasing() + "\n".join(lines) + "\n")
        self._shown = len(lines)

    def _erasing(self) -> str:
        return terminal.erasing(self._shown) if self._shown else ""
