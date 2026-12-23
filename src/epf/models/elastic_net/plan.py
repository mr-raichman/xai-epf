"""The elastic net's family, as a pass plans it."""

from epf.models.elastic_net.name import NAME
from epf.models.elastic_net.normal_consistency import NORMAL_CONSISTENCY
from epf.models.hyperparameters import MAX_ITER
from epf.parameters import THREADS

# La família, com la planifica una passada: tots els números fixos que llegeixen els
# seus trials i els seus ajustos, i les `BEST` millors diferents de cada seed de la seva
# pròpia cerca.
FAMILIES = {
    NAME: {
        "fixed": {
            "max_iter": MAX_ITER,
            "normal_consistency": NORMAL_CONSISTENCY,
            "threads": THREADS,
        },
        "kept": "BEST",
        "searched_as": NAME,
        "ljung_box_tested": True,
        "interpreted": True,
        "benchmark": False,
        "selection": True,
    }
}
