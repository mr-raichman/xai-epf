"""The copy of a search's study a pass keeps: whole, made by SQLite itself."""


def copied(store, path):
    """Copia sencer el study de `store` a `path`, si encara no hi és.

    La còpia la fa SQLite, que llegeix el study com qualsevol connexió seva, sencer o
    gens; i s'escriu a `<nom>.part` abans de portar el seu nom.
    """
    from epf.shared.whole_files import partial_file

    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = partial_file.partial(path)
    partial.unlink(missing_ok=True)
    # No els bytes del fitxer, que copiats a mig escriure o amb el diari que els desfà
    # al costat s'obririen sense cap error amb trials a mitges.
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
