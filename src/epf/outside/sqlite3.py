"""How a study's file is read as it stands: SQLite, the database that keeps it."""

import sqlite3

from epf.outside import contextlib


def copy(source, target):
    """Copy the database at `source`, whole or not at all, into the file `target`.

    SQLite reads it as any connection of its own does, so a database being written, or
    with the journal that undoes its half-written changes beside it, is copied as it
    stands once those are undone, and never to a state with trials half there.
    """
    with (
        contextlib.closing(sqlite3.connect(source)) as origin,
        contextlib.closing(sqlite3.connect(target)) as destination,
    ):
        origin.backup(destination)
