"""How a pass's folder is named, and each file in it.

A pass is named by its information set, in lower case, and the local day and month on
which it began, `with_price_27-10`, and a lean one carries a prefix in front.
"""

import datetime as dt
from pathlib import Path

from xai_epf import paths
from xai_epf.door import Door
from xai_epf.lean import Lean

_LEAN_PREFIX = "lean_"

_RECORD = "record.json"

# The fitted model of a seed and a configuration, by the configuration's rank in the
# seed's search, 0 the best.
_FITTED_MODEL = "seed_{seed}_{rank}.npz"


def passes(door: Door, lean: Lean, set_name: str) -> tuple[Path, ...]:
    """Return the folders of the passes of a kind and an information set, in order.

    No other folder beside them is a pass that can be continued.
    """
    named = f"{_opening(lean, set_name)}??-??"
    return door.glob(paths.passes(lean, set_name), named)


def new(lean: Lean, set_name: str, day: dt.date) -> Path:
    """Return the folder of a pass that begins on a day."""
    return paths.passes(lean, set_name) / f"{_opening(lean, set_name)}{day:%d-%m}"


def _opening(lean: Lean, set_name: str) -> str:
    return f"{_LEAN_PREFIX if lean else ''}{set_name.lower()}_"


def workers_log(where: Path) -> Path:
    """Return the file of what the processes of a pass write, and of what is told of it.

    The traces of what fails among it.
    """
    return where / "workers.log"


def matrix(where: Path, name: str) -> Path:
    return where / f"matrix_{name}.csv"


def of_family(where: Path, family: str) -> Path:
    return where / family


def record(where: Path, family: str) -> Path:
    return of_family(where, family) / _RECORD


def records(door: Door, where: Path) -> dict[str, Path]:
    """Return the record of each family of a pass that has one.

    Of a family the code no longer has too, from a pass begun with different code.
    """
    return {path.parent.name: path for path in door.glob(where, f"*/{_RECORD}")}


def study(where: Path, family: str, seed: int) -> Path:
    """Return the copy a pass keeps of the study its configurations came from."""
    return of_family(where, family) / f"seed_{seed}.db"


def fitted_model(where: Path, family: str, seed: int, rank: int) -> Path:
    return of_family(where, family) / _FITTED_MODEL.format(seed=seed, rank=rank)


def fitted_models(door: Door, where: Path, family: str) -> dict[tuple[int, int], Path]:
    """Return the fitted models a family has, by seed and rank, in their order."""
    named = _FITTED_MODEL.format(seed="*", rank="*")
    found = {_key(path): path for path in door.glob(of_family(where, family), named)}
    return dict(sorted(found.items()))


def _key(path: Path) -> tuple[int, int]:
    _, seed, rank = path.stem.split("_")
    return int(seed), int(rank)
