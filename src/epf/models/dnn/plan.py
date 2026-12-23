"""The network's family, as a pass plans it."""

from epf.models.dnn.fixed import FIXED

# Nom del model i de la seva família.
_NAME = "dnn"

# La família, com la planifica una passada: tots els números fixos que llegeixen els
# seus trials i els seus ajustos, i les `BEST` millors diferents de cada seed de la seva
# pròpia cerca.
FAMILIES = {
    _NAME: {
        "fixed": FIXED,
        "kept": "BEST",
        "searched_as": _NAME,
        "ljung_box_tested": True,
        "interpreted": True,
        "benchmark": False,
    }
}
