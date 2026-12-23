"""How a file, a matrix and a parameter set are fingerprinted: the SHA-256 of bytes."""

from collections.abc import Iterable


def hexdigest(chunks: Iterable[bytes]) -> str:
    """Return the fingerprint, in hexadecimal, of the bytes `chunks` gives, in order."""
    return _hashed(chunks).hex()


def number(chunks: Iterable[bytes], size: int) -> int:
    """Return the first `size` bytes of the fingerprint of `chunks`, as one integer.

    The bytes are read from the most significant, so that one list gives the same
    integer on every machine.
    """
    return int.from_bytes(_hashed(chunks)[:size], "big")


def _hashed(chunks: Iterable[bytes]) -> bytes:
    """Return the SHA-256 of the bytes `chunks` gives, in order."""
    import hashlib

    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(chunk)
    return digest.digest()
