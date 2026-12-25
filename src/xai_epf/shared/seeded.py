"""The seed of each random choice, drawn from the project's seed and what is chosen."""


def seeded(label: str, *parts: str | int) -> int:
    """Return the seed of a random choice, made of `PROJECT_SEED`, `label` and `parts`.

    `label` says what is chosen, and `parts` are its numbers, like the seed of the
    partition. Two different lists give independent seeds, and the same list the same
    seed in each process, as the `hash` of a text would not. It reads `PROJECT_SEED`
    when it is called. The seed is of 32 bits, those `numpy.random.seed` admits.
    """
    from xai_epf.outside import hashlib, json
    from xai_epf.parameters import PROJECT_SEED

    # The SHA-256 of the whole list, and not `SeedSequence`, which pads with zeros a
    # list of fewer than four words: `[a, b, c]` and `[a, b, c, 0]` would give one.
    return hashlib.number([json.encoded([PROJECT_SEED, label, *parts])], 4)
