"""What fingerprints a pass, by name: its code, dataset, matrices and libraries.

And which of them a pass is compared by, with the words that tell each one that differs.
"""

from epf.outside import hashlib

# How each fingerprint that is not the current one is called, that which began the pass
# or its continuation. The dataset's is saved and not compared: a new dataset with a
# series of another information set does not change the matrices of this one.
DIFFERENT = {
    "code": "un altre codi",
    "matrices": "unes altres matrius",
    "environment": "unes altres biblioteques",
}


def _code(package):
    """Return the fingerprint of a package, the SHA-256 of all its `.py` files.

    Each file enters it in the order of its path inside the package, written with `/`,
    and with this path before it. Windows line endings enter it as Linux ones, so that
    the same copy gives the same fingerprint on both systems; any other change, in a
    comment too, changes it.
    """
    found = {
        path.relative_to(package).as_posix(): path for path in package.rglob("*.py")
    }
    return hashlib.hexdigest(
        chunk
        for name in sorted(found)
        for chunk in (
            name.encode() + b"\n",
            found[name].read_bytes().replace(b"\r\n", b"\n") + b"\n",
        )
    )


def _environment(lock):
    """Return the fingerprint of the libraries, the SHA-256 of `uv.lock`.

    Windows line endings enter it as Linux ones.
    """
    return hashlib.hexdigest([lock.read_bytes().replace(b"\r\n", b"\n")])


def fingerprints(built):
    """Return the fingerprints of the code, the dataset, the matrices and the libraries.

    The dataset's is the one `output/data/dataset.json` saves, and the matrices', that
    of `built`.
    """
    from epf.shared import paths
    from epf.outside import json
    from epf.run.pass_fingerprints import matrices_fingerprint

    dataset = json.read(paths.DATASET_RECORD)["dataset"]
    return {
        "code": _code(paths.PACKAGE),
        "dataset": dataset,
        "matrices": matrices_fingerprint.fingerprint(built),
        "environment": _environment(paths.LOCK),
    }
