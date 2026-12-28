"""The seed of each random choice, drawn from the project's seed and what is chosen."""


def seeded(label: str, *parts: str | int) -> int:
    """Another label or number gives an independent seed, the same ones the same seed.

    It is the same in each process and on every machine, as the `hash` of a text would
    not be, and has 32 bits, those `numpy.random.seed` admits.
    """
    import hashlib
    import json

    from xai_epf.parameters import PROJECT_SEED

    # The SHA-256 of the whole list, and not `SeedSequence`, which pads with zeros a
    # list of fewer than four words: `[a, b, c]` and `[a, b, c, 0]` would give one.
    listed = json.dumps([PROJECT_SEED, label, *parts]).encode()
    return int.from_bytes(hashlib.sha256(listed).digest()[:4], "big")
