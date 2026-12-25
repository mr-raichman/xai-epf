"""Where each thing stands under the repository's root, the commands' output too."""

import pathlib

from xai_epf.parameters import Lean

# The package's folder, which holds this module's, and the repository's root, from which
# every path starts: the folder that holds `src/`, where the package is, because uv
# installs it editable; installed another way, it would be `site-packages`.
PACKAGE = pathlib.Path(__file__).parent.parent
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

# The dataset, the record of the downloaded files it was made from, and the figures that
# describe it, a folder per series.
DATA = _OUTPUT / "data"
DATASET = DATA / "dataset.csv"
DATASET_RECORD = DATA / "dataset.json"
DATA_FIGURES = DATA / "figures"


def runs(lean: Lean, set_name: str) -> pathlib.Path:
    """Return the folder of the lean or measurement passes of an information set."""
    return _of_set(lean, "runs", set_name)


def searches(lean: Lean, set_name: str) -> pathlib.Path:
    """Return the folder of the lean or measurement searches of an information set.

    There is a folder per family.
    """
    return _of_set(lean, "searches", set_name)


def _of_set(lean: Lean, kept: str, set_name: str) -> pathlib.Path:
    """Return the folder of what is `kept`, passes or searches, of an information set.

    A lean one is apart from the measurements.
    """
    return (_LEAN_OUTPUT if lean else _OUTPUT) / kept / set_name.lower()


def relative(path: pathlib.Path) -> str:
    """Return a path relative to the root and with `/`, as the console shows it."""
    return path.relative_to(_ROOT, walk_up=True).as_posix()
