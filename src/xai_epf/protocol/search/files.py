"""Where a search keeps its studies and its records."""

from pathlib import Path

from xai_epf.lean import Lean


def study(lean: Lean, set_name: str, family: str, seed: int) -> Path:
    return _of_seed(lean, set_name, family, seed, "db")


def record(lean: Lean, set_name: str, family: str, seed: int) -> Path:
    return _of_seed(lean, set_name, family, seed, "json")


def _of_seed(lean: Lean, set_name: str, family: str, seed: int, suffix: str) -> Path:
    from xai_epf.files import paths

    return paths.searches(lean, set_name) / family / f"seed_{seed}.{suffix}"
