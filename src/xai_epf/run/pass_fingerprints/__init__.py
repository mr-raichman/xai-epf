"""What fingerprints a pass, by name: its code, dataset, matrices and libraries.

And which of them a pass is compared by, with the words that tell each one that differs.
"""

import datetime as dt
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from xai_epf.door import Door
from xai_epf.outside import hashlib

# How each fingerprint that is not the current one is called, that which began the pass
# or its continuation. The dataset's is saved and not compared: a new dataset with a
# series of another information set does not change the matrices of this one.
DIFFERENT = {
    "code": "different code",
    "matrices": "other matrices",
    "environment": "other libraries",
}


def _code(door: Door, package: Path) -> str:
    """Return the fingerprint of a package, the SHA-256 of all its `.py` files.

    Each file enters it in the order of its path inside the package, written with `/`,
    and with this path before it. Windows line endings enter it as Linux ones, so that
    the same copy gives the same fingerprint on both systems; any other change, in a
    comment too, changes it.
    """
    found = {
        path.relative_to(package).as_posix(): path
        for path in door.glob(package, "**/*.py")
    }
    return hashlib.hexdigest(
        chunk
        for name in sorted(found)
        for chunk in (
            name.encode() + b"\n",
            door.read_once(found[name]).replace(b"\r\n", b"\n") + b"\n",
        )
    )


def _environment(door: Door, lock: Path) -> str:
    """Return the fingerprint of the libraries, the SHA-256 of `uv.lock`.

    Windows line endings enter it as Linux ones.
    """
    return hashlib.hexdigest([door.read_once(lock).replace(b"\r\n", b"\n")])


def fingerprints(
    door: Door,
    tables: Iterable[pd.DataFrame | pd.Series | None],
    deleted: dict[dt.date, str | list[str]],
    dataset: str,
) -> dict[str, str]:
    """Return the fingerprints of the code, the dataset, the matrices and the libraries.

    The dataset's is `dataset`, and the matrices', that of their `tables` and of their
    `deleted` days.
    """
    from xai_epf.run.pass_fingerprints import matrices_fingerprint
    from xai_epf.shared import paths

    return {
        "code": _code(door, paths.PACKAGE),
        "dataset": dataset,
        "matrices": matrices_fingerprint.fingerprint(tables, deleted),
        "environment": _environment(door, paths.LOCK),
    }
