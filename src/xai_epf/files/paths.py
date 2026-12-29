"""Where each thing stands under the repository's root, the commands' output too."""

import pathlib

from xai_epf.lean import Lean

# The package's folder, and the repository's root, from which every path starts: the
# folder that holds `src/`, where the package is, because uv installs it editable;
# installed another way, it would be `site-packages`.
PACKAGE = pathlib.Path(__file__).parent.parent
_ROOT = PACKAGE.parent.parent
KEYS = _ROOT / "api-keys"

LOCK = _ROOT / "uv.lock"

# The files as ESIOS serves them, where only the download writes.
DOWNLOADS = _ROOT / "downloads" / "fetched"

DATA = _ROOT / "data"

_OUTPUT = _ROOT / "output"
_LEAN_OUTPUT = _OUTPUT / "lean"


def series_figures(name: str) -> pathlib.Path:
    return DATA / "figures" / name


def passes(lean: Lean, set_name: str) -> pathlib.Path:
    return _of_set(lean, "passes", set_name)


def searches(lean: Lean, set_name: str) -> pathlib.Path:
    return _of_set(lean, "searches", set_name)


def _of_set(lean: Lean, kept: str, set_name: str) -> pathlib.Path:
    return (_LEAN_OUTPUT if lean else _OUTPUT) / kept / set_name.lower()


def relative(path: pathlib.Path) -> str:
    return path.relative_to(_ROOT, walk_up=True).as_posix()
