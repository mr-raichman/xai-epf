"""The copy of a search's study a pass keeps: whole, made by SQLite itself."""


def copied(store, path):
    """Copy the study of `store` whole to `path`, if it is not there yet.

    The copy is made by SQLite, which reads the study as any connection of its own does,
    whole or not at all; and it is written to `<name>.part` before bearing its name.
    """
    from epf.shared.whole_files import partial_file

    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = partial_file.partial(path)
    partial.unlink(missing_ok=True)
    # Not the bytes of the file, which copied half written or with the journal that
    # undoes them beside them would open without any error with half-done trials.
    _copy(store, partial)
    partial.replace(path)


def _copy(source, target):
    """Copy the database at `source`, whole or not at all, into the file `target`.

    SQLite reads it as any connection of its own does, so a database being written, or
    with the journal that undoes its half-written changes beside it, is copied as it
    stands once those are undone, and never to a state with trials half there.
    """
    import sqlite3

    from epf.outside import contextlib

    with (
        contextlib.closing(sqlite3.connect(source)) as origin,
        contextlib.closing(sqlite3.connect(target)) as destination,
    ):
        origin.backup(destination)
