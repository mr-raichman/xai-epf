"""xai_epf as a step of the smoke imports it: the project's own, its root the state's.

It stands in the state as `src/xai_epf/__init__.py`, before the project's on the path.
Each module is the project's file and not a copy or a link of it, so that python-praxis
sees which of them a step ran, and runs it again only where one of those changed. Only
`xai_epf.files.paths`, which finds where a command writes by the place of its own file,
is told that it stands here. A module laid beside this file is found before the
project's.

What says which code made a pass is then of what stands here alone, whatever the
project's is: another file laid here is other code.
"""

import datetime as dt
import os
import runpy
import sys
from collections.abc import Sequence
from importlib.abc import Loader
from importlib.machinery import ModuleSpec
from pathlib import Path
from typing import Self

_HERE = Path(__file__).parent
_REAL = dt.datetime
# 2037-01-01 at noon by UTC, the day python-praxis shows a step.
_NOW = 2114424000.0
# The variable that names the file of a situation's stand-in.
_STAND_IN = "STAND_IN"


def _run_own() -> None:
    """Run the project's `__init__.py` as this module, and find its modules there."""
    others = [each for each in sys.path if Path(each) != _HERE.parent]
    found, loader = _find(__name__, others)
    folders = found.submodule_search_locations or []
    globals()["__path__"] = [str(_HERE), *folders]
    loader.exec_module(sys.modules[__name__])


def _place_paths() -> None:
    """Import `xai_epf.files.paths` as a file below this folder."""
    from importlib import import_module, util

    folder = import_module(f"{__name__}.files")
    found, loader = _find(f"{folder.__name__}.paths", folder.__path__)
    module = util.module_from_spec(found)
    module.__file__ = str(_HERE / "files" / "paths.py")
    sys.modules[found.name] = vars(folder)["paths"] = module
    loader.exec_module(module)


def _find(name: str, folders: Sequence[str]) -> tuple[ModuleSpec, Loader]:
    from importlib.machinery import PathFinder

    found = PathFinder.find_spec(name, folders)
    if found is None or found.loader is None:
        raise ImportError(f"no {name} in {folders}")
    return found, found.loader


def _steady() -> None:
    """Put a stand-in of what the machine answers otherwise at each run.

    Its clock, which python-praxis holds still but for each wait of a library's threads;
    its load; both kept with every trial and every fit; and which of the tasks running
    ends first, which orders the log and the rows of a study's file: the first started
    is waited for, the others running meanwhile.
    """
    import importlib
    import time
    from multiprocessing import connection

    # Before its datetime changes: pandas builds types of its own over the library's.
    importlib.import_module("pandas")
    wait = connection.wait
    for module, answers in (
        (time, {"time": lambda: _NOW}),
        (dt, {"datetime": _Still}),
        (os, {"getloadavg": lambda: (1.0, 1.0, 1.0)}),
        (connection, {"wait": lambda ends, timeout=None: wait([*ends][:1], timeout)}),
    ):
        vars(module).update(answers)


class _Datetime(type):
    """Take any datetime for one of the stand-in's, where code asks what it is."""

    def __instancecheck__(cls, one: object) -> bool:
        return isinstance(one, _REAL)

    def __subclasscheck__(cls, one: type) -> bool:
        return issubclass(one, _REAL)


class _Still(_REAL, metaclass=_Datetime):
    """The library's own, its now always the same."""

    @classmethod
    def now(cls, tz: dt.tzinfo | None = None) -> Self:
        return cls.fromtimestamp(_NOW, tz)


# What a process hands another is made there again by these names.
_Still.__module__, _Still.__qualname__ = _REAL.__module__, _REAL.__qualname__


_steady()
_run_own()
_place_paths()
# What a situation puts in the place of anything else, a declaration of the study's or a
# library's function, before a module reads it: a file of Python, in each process.
if _STAND_IN in os.environ:
    runpy.run_path(os.environ[_STAND_IN])
