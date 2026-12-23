"""Where each thing stands under the repository's root, the commands' output too."""

import pathlib

# The package's folder, which holds this module's, and the repository's root, from which
# every path starts: the folder that holds `src/`, where the package is, because uv
# installs it editable; installed another way, it would be `site-packages`.
PACKAGE = pathlib.Path(__file__).resolve().parent.parent
_ROOT = PACKAGE.parent.parent
KEYS = _ROOT / "api-keys"

# The exact version of each library, which `uv run` installs before each command.
LOCK = _ROOT / "uv.lock"

# All that the commands write, and apart, the pass and the searches of a smoke.
_OUTPUT = _ROOT / "output"
_SMOKE_OUTPUT = _ROOT / "assaig_output"

# The files as ESIOS serves them, where only the download writes: a folder per
# indicator, `output/downloads/<series>_<number>/<year>.json`.
DOWNLOADS = _OUTPUT / "downloads"

# The dataset, the record of the downloaded files it was made from, and the figures that
# describe it, a folder per series.
DATA = _OUTPUT / "data"
DATASET = DATA / "dataset.csv"
DATASET_RECORD = DATA / "dataset.json"
DATA_FIGURES = DATA / "figures"


def runs(smoke, set_name):
    """Return the folder of the smoke or measurement passes of an information set."""
    return (_SMOKE_OUTPUT if smoke else _OUTPUT) / "runs" / set_name.lower()


def searches(smoke, set_name):
    """Return the folder of the smoke or measurement searches of an information set.

    There is a folder per family.
    """
    return (_SMOKE_OUTPUT if smoke else _OUTPUT) / "searches" / set_name.lower()


def relative(path):
    """Return a path relative to the root and with `/`, as the console shows it."""
    return pathlib.Path(path).relative_to(_ROOT, walk_up=True).as_posix()
