"""How far each family has got, as a block of the terminal shows it.

In a terminal the block is written again in its place as the pass advances; outside one,
only the seeds that finish and those that fail are said, a line each.
"""

from collections.abc import Mapping, Sequence

from xai_epf import terminal

# The tasks of a kind done, or the seeds, of how many, and the word for one of them.
type Count = tuple[int, int, str]

# The end of a cut line.
_MORE = "..."

# Each process that does a task of a family, on its line.
_WORKER = "·"

# The kinds of a seed's tasks, in the order of their columns: the trials of its search
# and its fits.
_KINDS = ("trial", "fit")


def aligned(columns: Mapping[str, Sequence[Count | None]]) -> dict[str, str]:
    """Return the line of counts of each family, aligned with the others, by the name.

    `columns` gives of each family, in order, the count of its seeds and that of each
    kind of task, or `None` that of a kind it does not do:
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


def _column(counts: Sequence[Count | None]) -> list[str]:
    """Return the text of each count of a column, all as wide and their digits aligned.

    The text of a count that is `None` is blank.
    """
    digits = max(len(str(count[1])) for count in counts if count)
    texts = [_tally(*count, digits) if count else "" for count in counts]
    width = max(map(len, texts))
    return [f"{text:<{width}}" for text in texts]


def _tally(done: int, total: int, word: str, digits: int = 0) -> str:
    """Return `3/10 seeds`, each number as wide as `digits`."""
    many = word if total == 1 else f"{word}s"
    return f"{done:>{digits}}/{total:<{digits}} {many}"


def _cut(line: str, columns: int) -> str:
    """Return the first row of `line` cut at `columns` columns.

    If it takes anything out, it ends with what fits of `_MORE`. With 0 columns, which
    is how a terminal that does not say its width answers, it does not cut it for
    length.
    """
    first, newline, _ = line.partition("\n")
    # A column of margin: some terminals break the line that reaches it.
    room = columns - 1 if columns else len(first) + len(_MORE)
    if len(first) <= room and not newline:
        return first
    return first[: max(room - len(_MORE), 0)] + _MORE[:room]


class Progress:
    """The block of a pass, from its title to its last state.

    `planned` are the seeds of each family, each with a pair `(tasks, done)` per kind of
    `_KINDS`, without a kind the family does not do: the trials are of a family that is
    searched, the fits of one that is fitted. `failed` are the seeds that failed, by
    family and seed, in the order in which they did.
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
        """Count a process that begins a task of a family."""
        self._working[family] += 1
        self._draw()

    def advance(self, family: str, seed: int, kind: str) -> None:
        """Count a task that is done, and the seed where it was its last."""
        self._working[family] -= 1
        self._done[family][seed][kind] += 1
        self._draw()
        last = kind == self._last(family, seed) and self._finished(family, seed)
        if last and not self._live:
            counts = [_tally(*count) for count in self._counts(family) if count]
            terminal.write(f"{family}: {'    '.join(counts)}\n")

    def plan(self, family: str, seed: int, fits: int) -> None:
        """Put how many fits a seed has, once its configurations are chosen."""
        self._tasks[family][seed]["fit"] = fits
        self._draw()

    def fail(self, family: str, seed: int, message: str) -> None:
        """Count a task that failed, and its seed as `stop` does.

        The tasks of the seed that were already being done can fail too.
        """
        self._working[family] -= 1
        self.stop(family, seed, message)

    def stop(self, family: str, seed: int, message: str) -> None:
        """Count a seed that failed, the first time, and say why."""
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
        """Say whether a seed has failed, and no other task of it is to be done."""
        return (family, seed) in self.failed

    def close(self) -> None:
        """Leave the last state, its lines whole, as they are not written again.

        No process does anything in it: either they have finished, or they were stopped.
        """
        self._working = dict.fromkeys(self._working, 0)
        if self._live:
            self._put(self._lines())

    def _last(self, family: str, seed: int) -> str:
        """Return the kind of the task a seed ends with.

        A family that is searched only for another ends with its trials.
        """
        return "fit" if "fit" in self._tasks[family][seed] else "trial"

    def _finished(self, family: str, seed: int) -> bool:
        last = self._last(family, seed)
        return self._done[family][seed][last] >= self._tasks[family][seed][last]

    def _counts(self, family: str) -> list[Count | None]:
        """Return the counts of a family, as `aligned` takes them."""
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
        """Return the line of a family: its count, who works on it and what failed.

        The processes stand in one column, past the `longest` count.
        """
        working = _WORKER * self._working[family]
        line = f"{count:<{longest}}    {working}" if working else count
        failed = sum(one == family for one, _ in self.failed)
        return f"{line}, {failed} failed" if failed else line

    def _draw(self) -> None:
        """Write the block again in its place, each line cut at one row.

        Outside a terminal it writes nothing.
        """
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
        """Return what erases the written block, nothing where none is."""
        return terminal.erasing(self._shown) if self._shown else ""
