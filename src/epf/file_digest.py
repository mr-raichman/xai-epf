"""A file's digest, by which one that changed since it was read is told."""


def digest(path):
    """Torna la SHA-256 d'un fitxer, en hexadecimal."""
    from epf.outside import hashlib

    return hashlib.hexdigest([path.read_bytes()])
