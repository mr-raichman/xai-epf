"""The project's one door to what is outside the process: its files and its processes.

Every file read, written or asked after and every process started goes through it. It
holds each answer for a moment, the span in which nothing the project does or waits for
could change what a trip outside gives: an asking made twice in a moment is one trip.
What its moment is known to need once only passes through it: that it was asked is held,
and nothing of what it gave. A runner builds one door for a moment and hands it down. A
write ends the moment of what it changes.
"""

import subprocess
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from concurrent.futures import ProcessPoolExecutor
    from io import BytesIO

    import numpy as np
    import pandas as pd
    from numpy.typing import ArrayLike

# what start returns: the process, for the caller to wait on and end
type Started = subprocess.Popen[str]

# what a process that changes what it cannot name changes: every path
_EVERYTHING = Path("/")


class Door:
    def __init__(self) -> None:
        # each answer, keyed by its asking: a kind, then what it asks of. A run of a
        # project's tests replaces this dict with one that refuses a key looked up
        # twice: each asking looks its key up in it before it stores one.
        self._held: dict[tuple[object, ...], object] = {}

    def read_text(self, path: Path) -> str:
        return self.read_bytes(path).decode("utf-8")

    def read_bytes(self, path: Path) -> bytes:
        return self._about("bytes", path, Path.read_bytes)

    def read_once(self, path: Path) -> bytes:
        """Return the bytes of a file its moment needs once, and hold none of them."""
        return self._passing("once", path, Path.read_bytes)

    def read_arrays(
        self, path: Path, names: Sequence[str] | None = None
    ) -> "dict[str, np.ndarray]":
        """Return the arrays of a file its moment needs once, and hold none of them.

        Each by its name; those of `names` alone, where it is handed.
        """
        return self._passing("arrays", path, lambda at: _arrays(at, names))

    def exists(self, path: Path) -> bool:
        return self._about("exists", path, Path.exists)

    def is_file(self, path: Path) -> bool:
        return self._about("file", path, Path.is_file)

    def is_dir(self, path: Path) -> bool:
        return self._about("dir", path, Path.is_dir)

    def is_symlink(self, path: Path) -> bool:
        return self._about("symlink", path, Path.is_symlink)

    def size(self, path: Path) -> int:
        return self._about("size", path, lambda at: at.stat().st_size)

    def modified(self, path: Path) -> float:
        """Return when a file last changed, in seconds since the epoch."""
        return self._about("modified", path, lambda at: at.stat().st_mtime)

    def which(self, program: str) -> str | None:
        from shutil import which

        return self._asked(("which", program), lambda: which(program))

    def find_temporary(self) -> Path:
        from tempfile import gettempdir

        return self._asked(("temporary", _EVERYTHING), lambda: Path(gettempdir()))

    def resolve(self, path: Path) -> Path:
        return self._about("resolve", path, Path.resolve)

    def iterdir(self, path: Path) -> tuple[Path, ...]:
        return self._about("iterdir", path, lambda at: tuple(sorted(at.iterdir())))

    def glob(self, path: Path, pattern: str) -> tuple[Path, ...]:
        return self._about(
            f"glob {pattern}", path, lambda at: tuple(sorted(at.glob(pattern)))
        )

    def write(self, path: Path, content: str | bytes) -> None:
        """Write a file whole, its folders made first, the old one replaced at once."""
        self._change(path, lambda at: _whole(at, content))

    def append(self, path: Path, lines: Sequence[str]) -> None:
        """Append lines to a file, made with its folders where it is not there yet.

        Written in one write, so that another process's lines do not come between them.
        """
        self._change(path, lambda at: _appended(at, lines))

    def append_output(self, path: Path) -> None:
        """Append to a file all this process writes from now on, output and errors.

        The file is made with its folders where it is not there yet. It is done at the
        descriptors, so that what a C library writes goes too.
        """
        self._change(path, _taking_output)

    def mkdir(self, path: Path) -> None:
        self._change(path, lambda at: at.mkdir(parents=True, exist_ok=True))

    def unlink(self, path: Path) -> None:
        self._change(path, lambda at: at.unlink(missing_ok=True))

    def rmtree(self, path: Path) -> None:
        from shutil import rmtree

        self._change(path, rmtree)

    def make_link(self, link: Path, target: Path) -> None:
        self._change(link, lambda at: _linked(at, target))

    def copy(self, source: Path, target: Path) -> None:
        """Copy a file, or a folder with all it holds, to a target.

        A file replaces the target; a folder is merged into it, its files replacing the
        ones of the same name. A folder's links are copied as links, and its sockets are
        left out.
        """
        self._change(target, lambda at: _copied(at, _at(source)))

    def copy_database(self, source: Path, target: Path) -> None:
        """Copy a SQLite database whole to a target, by SQLite itself.

        One being written, or with the journal that undoes its half-written changes
        beside it, is copied as it stands once those are undone: its bytes alone would
        open without any error with half of a change in them.
        """
        part = target.with_name(f"{target.name}.part")
        self.mkdir(target.parent)
        # what a copy that stopped left there, which SQLite would write into
        self.unlink(part)
        self._change(part, lambda at: _copied_database(at, _at(source)))
        self.replace(part, target)

    def replace(self, source: Path, target: Path) -> None:
        try:
            self._change(source, lambda at: at.replace(_at(target)))
        finally:
            self._end(target)

    def keep(self, text: str, *, prefix: str = "", suffix: str = "") -> Path:
        """Write a text to a new file of the temporary folder, left there; return it."""
        from tempfile import NamedTemporaryFile

        with NamedTemporaryFile(prefix=prefix, suffix=suffix, delete=False) as file:
            made = Path(file.name)
        self.write(made, text)
        return made

    @contextmanager
    def make_temporary(self) -> Iterator[Path]:
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as folder:
            try:
                yield Path(folder)
            finally:
                self._end(Path(folder))

    def end_moment(self) -> None:
        """End the moment of every answer held, for a wait: each is asked anew after.

        What is waited for, a person's answer among it, changes what is outside by no
        write of this door's that would end it.
        """
        self._held.clear()

    def run(
        self,
        command: Sequence[str],
        *,
        cwd: Path | None = None,
        environment: Mapping[str, str] | None = None,
        text: str | None = None,
        merged: bool = False,
        changing: Sequence[Path] = (),
    ) -> subprocess.CompletedProcess[str]:
        """Start a process and return how it ran: its status and what it printed.

        What it prints as errors is in the stream of what it prints where `merged`, and
        apart where not. A process that changes nothing is asked once a moment: its
        answer is held, and the same command asked again in that moment is not run
        again. One that changes files names them in `changing`: it runs each time, and
        the moment of each named path ends after it, with every held answer of a
        process. One that changes what it cannot name names `Path("/")`, which ends
        every held answer.
        """
        where = None if cwd is None else _at(cwd)
        if not changing:
            variables = (
                None if environment is None else tuple(sorted(environment.items()))
            )
            key = ("run", tuple(command), where, variables, text, merged)
            return self._asked(
                key, lambda: _start(command, where, environment, text, merged=merged)
            )
        try:
            return _start(command, where, environment, text, merged=merged)
        finally:
            for path in changing:
                self._end(path)

    def start(
        self,
        command: Sequence[str],
        *,
        cwd: Path | None = None,
        environment: Mapping[str, str] | None = None,
        detached: bool = False,
        caught: bool = False,
    ) -> Started:
        """Start a process and leave it running, for the caller to wait on and end.

        Nothing of it is held, and every answer held ends: it may change what it cannot
        name. Detached, it has a session of its own and none of this process's streams;
        otherwise it shares them. Caught, its printed output and its errors are one
        stream the caller reads.
        """
        printed, errors = (
            (subprocess.PIPE, subprocess.STDOUT)
            if caught
            else (subprocess.DEVNULL, subprocess.DEVNULL)
            if detached
            else (None, None)
        )
        started = subprocess.Popen(
            command,
            cwd=None if cwd is None else _at(cwd),
            env=None if environment is None else dict(environment),
            stdin=subprocess.DEVNULL if detached else None,
            stdout=printed,
            stderr=errors,
            start_new_session=detached,
            text=True,
        )
        self._end(_EVERYTHING)
        return started

    @contextmanager
    def make_pool(
        self,
        workers: int,
        started: Callable[..., None],
        handed: tuple[object, ...],
    ) -> Iterator["ProcessPoolExecutor"]:
        """Start each task given to a pool in a new process, up to `workers` at once.

        Each process begins by calling `started` with what is `handed`. Every answer
        held ends with the pool: its processes may change what they cannot name.
        """
        from concurrent.futures import ProcessPoolExecutor

        try:
            # A new process for each task: for each training step it traces, TensorFlow
            # registers a gradient that it never deletes and that keeps the network's
            # variables. A pool with a limit of tasks per process starts them with
            # `spawn`, each a new interpreter.
            with ProcessPoolExecutor(
                workers, initializer=started, initargs=handed, max_tasks_per_child=1
            ) as pool:
                yield pool
        finally:
            self.end_moment()

    def _about[Answer](
        self, kind: str, path: Path, ask: Callable[[Path], Answer]
    ) -> Answer:
        at = _at(path)
        return self._asked((kind, at), lambda: ask(at))

    def _passing[Answer](
        self, kind: str, path: Path, ask: Callable[[Path], Answer]
    ) -> Answer:
        """Ask what its moment needs once: that it was asked is held, never the answer.

        So a run of a project's tests tells it asked twice, as it tells what is held.
        """
        at = _at(path)
        if (kind, at) not in self._held:
            self._held[kind, at] = None
        return ask(at)

    def _asked[Answer](
        self, key: tuple[object, ...], ask: Callable[[], Answer]
    ) -> Answer:
        from typing import cast

        if key not in self._held:
            self._held[key] = ask()
        return cast("Answer", self._held[key])

    def _change(self, path: Path, change: Callable[[Path], object]) -> None:
        """Change what a path names, and end the moment of what that changes.

        Ended where the change raised too, which may have changed part of it.
        """
        at = _at(path)
        try:
            change(at)
        finally:
            self._end(at)

    def _end(self, path: Path) -> None:
        """End the moment of what a write at a path changes.

        The answers about the path, about what it holds and about what holds it, and
        those of every process run and program looked up, which may have read any file.
        """
        import contextlib

        at = _at(path)
        for key in list(self._held):
            about = key[1]
            if key[0] in ("run", "which") or (
                isinstance(about, Path)
                and (about == at or at in about.parents or about in at.parents)
            ):
                # another thread may have ended it already
                with contextlib.suppress(KeyError):
                    del self._held[key]


def packed(arrays: "Mapping[str, ArrayLike]") -> bytes:
    """Return what a file of arrays holds, each by its name."""
    from io import BytesIO

    import numpy as np

    file = BytesIO()
    # `np.load` reads no pickled object, so none is written.
    np.savez(file, allow_pickle=False, **arrays)
    return file.getvalue()


def unpacked(content: bytes) -> "dict[str, np.ndarray]":
    """Return the arrays that what a file of them holds gives, each by its name."""
    from io import BytesIO

    return _arrays(BytesIO(content), None)


def tabled(content: bytes) -> "pd.DataFrame":
    """Return the table that what a CSV file holds gives."""
    from io import BytesIO

    import pandas as pd

    # `round_trip`, the only pandas reader that returns exactly what was written: the
    # default one changes `0.1 + 0.2`.
    return pd.read_csv(BytesIO(content), float_precision="round_trip", encoding="utf-8")


def _arrays(
    file: "Path | BytesIO", names: Sequence[str] | None
) -> "dict[str, np.ndarray]":
    import numpy as np

    with np.load(file) as found:
        return {name: found[name] for name in names or found.files}


def _at(path: Path) -> Path:
    """Return a path as the file it names, whatever directory the process is in."""
    from os.path import abspath

    return Path(abspath(path))


def _linked(at: Path, target: Path) -> None:
    at.parent.mkdir(parents=True, exist_ok=True)
    at.symlink_to(target)


def _copied(at: Path, source: Path) -> None:
    from shutil import Error, copy2, copytree

    if source.is_dir():
        # copytree copies a folder into itself without end, a link leading there too
        if at.resolve().is_relative_to(source.resolve()):
            raise Error(f"{source} cannot be copied into itself, to {at}")
        copytree(source, at, symlinks=True, dirs_exist_ok=True, ignore=_sockets)
    else:
        at.parent.mkdir(parents=True, exist_ok=True)
        copy2(source, at)


def _sockets(folder: str, names: list[str]) -> list[str]:
    """List the sockets of a folder, which a copy cannot make.

    A copied state folder may hold a tmux server's socket.
    """
    import stat

    return [name for name in names if stat.S_ISSOCK(Path(folder, name).lstat().st_mode)]


def _copied_database(at: Path, source: Path) -> None:
    import sqlite3
    from contextlib import closing

    with (
        closing(sqlite3.connect(source)) as origin,
        closing(sqlite3.connect(at)) as copy,
    ):
        origin.backup(copy)


def _whole(at: Path, content: str | bytes) -> None:
    at.parent.mkdir(parents=True, exist_ok=True)
    part = at.with_name(f"{at.name}.part")
    if isinstance(content, str):
        part.write_text(content, encoding="utf-8")
    else:
        part.write_bytes(content)
    part.replace(at)


def _appended(at: Path, lines: Sequence[str]) -> None:
    at.parent.mkdir(parents=True, exist_ok=True)
    with at.open("a", encoding="utf-8") as file:
        file.write("".join(f"{line}\n" for line in lines))


def _taking_output(at: Path) -> None:
    import os

    at.parent.mkdir(parents=True, exist_ok=True)
    with at.open("a", encoding="utf-8") as file:
        os.dup2(file.fileno(), 1)
        os.dup2(file.fileno(), 2)


def _start(
    command: Sequence[str],
    cwd: Path | None,
    environment: Mapping[str, str] | None,
    text: str | None,
    *,
    merged: bool,
) -> subprocess.CompletedProcess[str]:
    """Start a process: both its streams caught, its failure left for the caller."""
    return subprocess.run(
        command,
        cwd=cwd,
        env=None if environment is None else dict(environment),
        input=text,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT if merged else subprocess.PIPE,
        text=True,
        check=False,
    )
