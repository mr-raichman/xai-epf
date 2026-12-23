"""The seed of each random choice, drawn from the project's seed and what is chosen."""


def seeded(label, *parts):
    """Torna la seed d'una tria a l'atzar, feta de `PROJECT_SEED`, `label` i `parts`.

    `label` diu què es tria, i `parts` són els seus números, com la seed de la
    partició. Dues llistes diferents donen seeds independents, i la mateixa llista la
    mateixa seed a cada procés, com no faria el `hash` d'un text. Llegeix
    `PROJECT_SEED` en cridar-la. La seed és de 32 bits, els que admet
    `numpy.random.seed`.
    """
    from epf.outside import hashlib, json
    from epf.parameters import PROJECT_SEED

    # La SHA-256 de la llista sencera, i no `SeedSequence`, que omple amb zeros una
    # llista de menys de quatre paraules: `[a, b, c]` i `[a, b, c, 0]` en donarien una.
    return hashlib.number([json.encoded([PROJECT_SEED, label, *parts])], 4)
