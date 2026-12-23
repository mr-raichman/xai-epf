"""A file's digest, by which one that changed since it was read is told."""


def digest(path):
    """Return the SHA-256 of a file, in hexadecimal."""
    from epf.outside import hashlib

    return hashlib.hexdigest([path.read_bytes()])
