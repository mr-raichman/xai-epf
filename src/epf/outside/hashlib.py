"""How a file, a matrix and a parameter set are fingerprinted: the SHA-256 of bytes."""

import hashlib


def hexdigest(chunks):
    """Return the fingerprint of the bytes `chunks` gives one after another, in hexadecimal."""
    return _hashed(chunks).hexdigest()


def number(chunks, size):
    """Return the first `size` bytes of the fingerprint of `chunks`, as one integer.

    The bytes are read from the most significant, so that one list gives the same
    integer on every machine.
    """
    return int.from_bytes(_hashed(chunks).digest()[:size], "big")


def _hashed(chunks):
    """Return the SHA-256 fed with the bytes `chunks` gives, in order."""
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(chunk)
    return digest
