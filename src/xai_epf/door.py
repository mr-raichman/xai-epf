"""The project's one door to what is outside the process: its files and its processes.

Every file read, written or asked after and every process started goes through it. The
door is the project's own code: what has to be done even where that code cannot run uses
none of it, and reaches by itself what it needs, until it is done. The door holds each
answer for a moment, the span in which nothing the project does or waits for could
change what a trip outside gives: an asking made twice in a moment is one trip. A runner
builds one door for a moment and hands it down. A write ends the moment of what it
changes.
"""

import os
import sqlite3
import subprocess
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import closing, contextmanager, suppress
from pathlib import Path
from stat import S_ISDIR, S_ISLNK
from typing import TYPE_CHECKING, BinaryIO, Literal, NoReturn

if TYPE_CHECKING:
    from multiprocessing.context import SpawnProcess


# what start returns: the process, for the caller to wait on and end
type Started = subprocess.Popen[str]

# what a process that changes what it cannot name changes: every path
_EVERYTHING = Path("/")
# where the system shows a process each file it holds open, by its number
_REACHED = "/proc/self/fd"
# how many bytes of a file are copied at once at the most
_PART = 1 << 30


class Door:
    def __init__(self) -> None:
        # each answer, keyed by its asking: a kind, then what it asks of. A run of a
        # project's tests replaces this dict with one that writes each key looked up
        # down, and tells an asking made twice: each asking looks its key up in it
        # before it stores one.
        self._held: dict[tuple[object, ...], object] = {}

    def read_text(self, path: Path) -> str:
        return self.read_bytes(path).decode("utf-8")

    def read_bytes(self, path: Path) -> bytes:
        return self._about("bytes", path, Path.read_bytes)

    def exists(self, path: Path) -> bool:
        return self._about("exists", path, Path.exists)

    def is_file(self, path: Path) -> bool:
        return self._about("file", path, Path.is_file)

    def is_dir(self, path: Path) -> bool:
        return self._about("dir", path, Path.is_dir)

    def is_symlink(self, path: Path) -> bool:
        return self._about("symlink", path, Path.is_symlink)

    def read_link(self, path: Path) -> Path:
        return self._about("link", path, Path.readlink)

    def size(self, path: Path) -> int:
        return self._about("size", path, lambda at: at.stat().st_size)

    def changed(self, path: Path) -> int:
        """Tell when the disk last changed what stands at a path, in nanoseconds.

        A link's own, and a folder's where a name in it came or went.
        """
        return self._about("changed", path, lambda at: at.lstat().st_ctime_ns)

    def modified(self, path: Path) -> float:
        """Return when what a file holds was written, in seconds since the epoch."""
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

    def look(self, path: Path) -> dict[str, os.stat_result]:
        """Look at a file, or at a folder and all it holds, following no link.

        What the disk says of each, by its path from the one asked, whose own is a dot.
        A folder closed to the person who runs this is told, and nothing in it.
        """
        return self._about("look", path, _looked)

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

    @contextmanager
    def open(self, path: Path, mode: Literal["rb", "r+b", "xb"]) -> Generator[BinaryIO]:
        """Open a file for the block, to read or write it in parts, or to lock it.

        Nothing read of it is held, however much it is, and its moment ends with the
        block where it was opened to be written.
        """
        at = _at(path)
        try:
            with at.open(mode) as file:
                yield file
        finally:
            if mode != "rb":
                self._end(at)

    def fill(self, path: Path, files: Mapping[str, str | Path]) -> None:
        """Copy into a folder what each file holds, to its path in the folder.

        One that is a link, a pipe or a folder is an OSError, and not followed.
        """
        self._change(path, lambda at: _filled(at, files))

    def restore(self, path: Path, files: Mapping[str, tuple[int, int]]) -> None:
        """Set the mode and the date of files of a folder, each by its path in it.

        The date is when it was written, in nanoseconds. A link has its date alone set,
        and not what it leads to.
        """
        self._change(path, lambda at: _restored(at, files))

    def name_again(self, path: Path, target: Path) -> None:
        """Give a file one name more, a hard link."""
        self._change(path, lambda at: at.hardlink_to(_at(target)))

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

    def is_whole_database(self, path: Path) -> bool:
        """Tell whether a file is a SQLite database with none of its pages damaged.

        One that cannot be opened is an OSError.
        """
        return self._about("database", path, _whole_database)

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
    def make_temporary(self) -> Generator[Path]:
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
        fed: bool = False,
        handed: Sequence[int] = (),
    ) -> Started:
        """Start a process and leave it running, for the caller to wait on and end.

        Nothing of it is held, and every answer held ends: it may change what it cannot
        name. Detached, it has a session of its own and none of this process's streams;
        otherwise it shares them. Caught, its printed output and its errors are one
        stream the caller reads. Fed, its input is one the caller writes. Of the files
        this process holds open, it is handed those whose numbers `handed` lists.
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
            stdin=subprocess.PIPE if fed else subprocess.DEVNULL if detached else None,
            stdout=printed,
            stderr=errors,
            start_new_session=detached,
            pass_fds=handed,
            text=True,
        )
        self._end(_EVERYTHING)
        return started

    def spawn(
        self, function: Callable[..., None], handed: tuple[object, ...]
    ) -> "SpawnProcess":
        """Start a process that calls a function, and leave it running, to wait on.

        The process is a new interpreter, with this one's variables, which imports the
        function by its name: it stands at the top of a module. Nothing of it is held,
        and every answer held ends: it may change what it cannot name.
        """
        import multiprocessing

        process = multiprocessing.get_context("spawn").Process(
            target=function, args=handed
        )
        process.start()
        self._end(_EVERYTHING)
        return process

    def _about[Answer](
        self, kind: str, path: Path, ask: Callable[[Path], Answer]
    ) -> Answer:
        at = _at(path)
        if str(at).startswith(f"{_REACHED}/"):
            # its number is another file's once the block that reached it ends
            return ask(at)
        return self._asked((kind, at), lambda: ask(at))

    def _asked[Answer](
        self, key: tuple[object, ...], ask: Callable[[], Answer]
    ) -> Answer:
        if key in self._held:
            from typing import cast

            # another thread may have ended it since
            with suppress(KeyError):
                return cast("Answer", self._held[key])
        answer = self._held[key] = ask()
        return answer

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
        # compared by parts: as texts closed with `/`, no Windows path holds another
        changed = _at(path)
        for key in list(self._held):
            about = key[1]
            if key[0] in ("run", "which") or (
                isinstance(about, Path)
                and (about.is_relative_to(changed) or changed.is_relative_to(about))
            ):
                # another thread may have ended it already
                with suppress(KeyError):
                    del self._held[key]


def replace_process(program: str, words: Sequence[str]) -> NoReturn:
    """Replace this process by a program, which takes its place, handed the words."""
    os.execvp(program, [program, *words])


@contextmanager
def reach(path: Path, below: str) -> Generator[Path]:
    """Reach for the block what stands below a folder, following no link below it.

    For a folder whoever writes in is not trusted, a link there leading anywhere: one on
    the way, or at its end, is an OSError, as nothing there is, and a name that climbs a
    ValueError. The path given is of what was reached, whatever takes its place
    meanwhile, and holds in the block alone: a door asked about it holds no answer.
    """
    from errno import ELOOP

    names = Path(below).parts
    if ".." in names or Path(below).is_absolute():
        raise ValueError(f"{below} names nothing below {path}")
    reached = os.open(_at(path), os.O_PATH | os.O_DIRECTORY)
    try:
        for name in names:
            inside = os.open(f"{_REACHED}/{reached}/{name}", os.O_PATH | os.O_NOFOLLOW)
            os.close(reached)
            reached = inside
            if S_ISLNK(os.fstat(reached).st_mode):
                raise OSError(ELOOP, os.strerror(ELOOP), f"{path}/{below}")
        yield Path(f"{_REACHED}/{reached}")
    finally:
        os.close(reached)


def _at(path: Path) -> Path:
    """Return a path as the file it names, whatever directory the process is in."""
    return Path(os.path.abspath(path))


def _looked(at: Path) -> dict[str, os.stat_result]:
    from collections import deque

    # what was reached is itself shown as a link to it, and nothing in it is
    found = {".": at.stat() if str(at.parent) == _REACHED else at.lstat()}
    left = deque([""] if S_ISDIR(found["."].st_mode) else [])
    while left:
        inside = _looked_in(at, left.popleft())
        found |= inside
        left.extend(_folders(inside))
    return found


def _looked_in(at: Path, prefix: str) -> dict[str, os.stat_result]:
    found = {}
    # another process may take out a file, or this folder, since it was listed, and put
    # a link in its place
    with suppress(FileNotFoundError, NotADirectoryError, PermissionError):
        kept = os.O_NOFOLLOW if prefix else 0
        folder = os.open(at / prefix, os.O_RDONLY | os.O_DIRECTORY | kept)
        try:
            with os.scandir(folder) as inside:
                for each in inside:
                    with suppress(FileNotFoundError):
                        found[prefix + each.name] = each.stat(follow_symlinks=False)
        finally:
            os.close(folder)
    return found


def _folders(found: Mapping[str, os.stat_result]) -> list[str]:
    """List each folder of what was looked at, as what its files' paths open with."""
    return [f"{path}/" for path, each in found.items() if S_ISDIR(each.st_mode)]


def _filled(at: Path, files: Mapping[str, str | Path]) -> None:
    from errno import EINVAL
    from stat import S_ISREG

    # whether the disk copies from the sources to the folder by itself, as one does that
    # shares the bytes of two files: known by the first
    shares = True
    for name, source in files.items():
        # opened without waiting for whoever would write to a pipe
        file = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            if not S_ISREG(os.fstat(file).st_mode):
                raise OSError(EINVAL, os.strerror(EINVAL), str(source))
            # a path as text: one of a Path's own for each file takes as long as the
            # copy
            shares = _poured(file, f"{at}/{name}", shares=shares)
        finally:
            os.close(file)


def _poured(file: int, target: str, *, shares: bool) -> bool:
    """Copy a file open to be read to a path; tell whether the disk did it by itself.

    By its number, and not by shutil, which opens and asks after each by its path anew:
    a state is thousands of small files, and that takes a third of the copy.
    """
    copied = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o666)
    try:
        if shares:
            try:
                while os.copy_file_range(file, copied, _PART):
                    pass
            except OSError:
                shares = False
        # goes on from where the disk stopped, at its end where that copied it all
        done = os.lseek(file, 0, os.SEEK_CUR)
        while sent := os.sendfile(copied, file, done, _PART):
            done += sent
    finally:
        os.close(copied)
    return shares


def _restored(at: Path, files: Mapping[str, tuple[int, int]]) -> None:
    from stat import S_IMODE

    for name, (mode, date) in files.items():
        file = at / name
        if not S_ISLNK(mode):
            file.chmod(S_IMODE(mode))
        os.utime(file, ns=(date, date), follow_symlinks=False)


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
    with (
        closing(sqlite3.connect(source)) as origin,
        closing(sqlite3.connect(at)) as copy,
    ):
        origin.backup(copy)


def _whole_database(at: Path) -> bool:
    # SQLite's own error does not say why one cannot be opened
    with at.open("rb"):
        pass
    with closing(sqlite3.connect(at)) as database:
        try:
            told = database.execute("PRAGMA integrity_check").fetchone()
        except sqlite3.OperationalError:
            # it says nothing of the file: another program has it locked
            raise
        except sqlite3.DatabaseError:
            return False
    return told == ("ok",)


def _whole(at: Path, content: str | bytes) -> None:
    at.parent.mkdir(parents=True, exist_ok=True)
    # a part of each write's own, so that two writing the file at once, of one process
    # or of two, each rename theirs whole
    part = at.with_name(f"{at.name}.{int.from_bytes(os.urandom(8))}.part")
    try:
        if isinstance(content, str):
            part.write_text(content, encoding="utf-8")
        else:
            part.write_bytes(content)
        part.replace(at)
    except BaseException:
        part.unlink(missing_ok=True)
        raise


def _appended(at: Path, lines: Sequence[str]) -> None:
    at.parent.mkdir(parents=True, exist_ok=True)
    with at.open("a", encoding="utf-8") as file:
        file.write("".join(f"{line}\n" for line in lines))


def _taking_output(at: Path) -> None:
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
