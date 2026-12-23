"""What fingerprints a pass, by name: its code, dataset, matrices and libraries.

And which of them a pass is compared by, with the words that tell each one that differs.
"""

from epf.outside import hashlib

# Com es diu cada empremta que no és la d'ara, la que va començar la passada o la
# seva continuació. La del dataset es desa i no s'hi compara: un dataset nou amb una
# sèrie d'un altre information set no canvia les matrius d'aquest.
DIFFERENT = {
    "code": "un altre codi",
    "matrices": "unes altres matrius",
    "environment": "unes altres biblioteques",
}


def _code(package):
    """Torna l'empremta d'un paquet, la SHA-256 de tots els seus fitxers `.py`.

    Cada fitxer hi entra en l'ordre del seu camí dins del paquet, escrit amb `/`, i amb
    aquest camí al davant. Els finals de línia de Windows hi entren com els de Linux,
    perquè una mateixa còpia doni la mateixa empremta als dos sistemes; qualsevol altre
    canvi, en un comentari també, la canvia.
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
    """Torna l'empremta de les biblioteques, la SHA-256 de `uv.lock`.

    Els finals de línia de Windows hi entren com els de Linux.
    """
    return hashlib.hexdigest([lock.read_bytes().replace(b"\r\n", b"\n")])


def fingerprints(built):
    """Torna les empremtes del codi, del dataset, de les matrius i de les biblioteques.

    La del dataset és la que desa `output/data/dataset.json`, i la de les matrius, la
    de `built`.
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
