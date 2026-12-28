"""Where each thing stands under the repository's root, the commands' output too."""

import pathlib

from xai_epf.lean import Lean

# The package's folder, and the repository's root, from which every path starts: the
# folder that holds `src/`, where the package is, because uv installs it editable;
# installed another way, it would be `site-packages`.
PACKAGE = pathlib.Path(__file__).parent
_ROOT = PACKAGE.parent.parent
KEYS = _ROOT / "api-keys"

# The exact version of each library, which `uv run` installs before each command.
LOCK = _ROOT / "uv.lock"

# All that the commands write, and apart, a lean pass and its searches.
_OUTPUT = _ROOT / "output"
_LEAN_OUTPUT = _ROOT / "lean_output"

# The files as ESIOS serves them, where only the download writes: a folder per
# indicator, `output/downloads/<series>_<number>/<year>.json`.
DOWNLOADS = _OUTPUT / "downloads"

# The dataset, the record of the downloaded files it was made from, and what describes
# it, a folder per series.
DATA = _OUTPUT / "data"


def series_figures(name: str) -> pathlib.Path:
    """Return the folder of the figures and the tables that describe a series."""
    return DATA / "figures" / name


def runs(lean: Lean, set_name: str) -> pathlib.Path:
    return _of_set(lean, "runs", set_name)


def searches(lean: Lean, set_name: str) -> pathlib.Path:
    """Return the folder of the searches of an information set, a folder a family."""
    return _of_set(lean, "searches", set_name)


def _of_set(lean: Lean, kept: str, set_name: str) -> pathlib.Path:
    return (_LEAN_OUTPUT if lean else _OUTPUT) / kept / set_name.lower()


def relative(path: pathlib.Path) -> str:
    """Return a path relative to the root and with `/`, as the console shows it."""
    return path.relative_to(_ROOT, walk_up=True).as_posix()
