"""How a pass's folder is named, and each file in it.

A pass is named by its information set and the local day and month on which it began,
`with_price_27-10`.
"""

import datetime as dt
from pathlib import Path

from xai_epf.files import paths
from xai_epf.lean import Lean
from xai_epf.system import System

_LEAN_PREFIX = "lean_"

_RECORD = "record.json"

# `rank` is the configuration's among those of its seed, 0 the best.
_FITTED_MODEL = "seed_{seed}_{rank}.npz"


def passes(system: System, lean: Lean, set_name: str) -> tuple[Path, ...]:
    """No folder there named otherwise is a pass that can be continued."""
    named = f"{_opening(lean, set_name)}??-??"
    return system.glob(paths.passes(lean, set_name), named)


def new(lean: Lean, set_name: str, day: dt.date) -> Path:
    return paths.passes(lean, set_name) / f"{_opening(lean, set_name)}{day:%d-%m}"


def _opening(lean: Lean, set_name: str) -> str:
    return f"{_LEAN_PREFIX if lean else ''}{set_name.lower()}_"


def workers_log(where: Path) -> Path:
    return where / "workers.log"


def matrix(where: Path, name: str) -> Path:
    return where / f"matrix_{name}.csv"


def of_family(where: Path, family: str) -> Path:
    return where / family


def record(where: Path, family: str) -> Path:
    return of_family(where, family) / _RECORD


def records(system: System, where: Path) -> dict[str, Path]:
    """Families the code no longer has are there too, of a pass begun by other code."""
    return {path.parent.name: path for path in system.glob(where, f"*/{_RECORD}")}


def study(where: Path, family: str, seed: int) -> Path:
    """Each is a copy of the one the seed's configurations came from."""
    return of_family(where, family) / f"seed_{seed}.db"


def fitted_model(where: Path, family: str, seed: int, rank: int) -> Path:
    return of_family(where, family) / _FITTED_MODEL.format(seed=seed, rank=rank)


def fitted_models(
    system: System, where: Path, family: str
) -> dict[tuple[int, int], Path]:
    named = _FITTED_MODEL.format(seed="*", rank="*")
    found = {_key(path): path for path in system.glob(of_family(where, family), named)}
    return dict(sorted(found.items()))


def _key(path: Path) -> tuple[int, int]:
    _, seed, rank = path.stem.split("_")
    return int(seed), int(rank)
