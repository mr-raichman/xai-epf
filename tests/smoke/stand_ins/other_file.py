"""NumPy writes another base than the one it is given."""

from typing import BinaryIO

import numpy as np

_REAL = np.savez


def _savez(file: BinaryIO, *, allow_pickle: bool, **arrays: np.ndarray) -> None:
    if "base" in arrays:
        arrays["base"] = arrays["base"] + 1
    _REAL(file, allow_pickle=allow_pickle, **arrays)


vars(np)["savez"] = _savez
