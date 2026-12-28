"""What a fingerprint is: the SHA-256 of some bytes, in order."""

from collections.abc import Iterable


def fingerprint(chunks: Iterable[bytes]) -> str:
    import hashlib

    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(chunk)
    return digest.hexdigest()
