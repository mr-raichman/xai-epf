"""The tree's family, as a pass plans it."""

from epf.models.hyperparameters import (
    MIN_CHILD_WEIGHT,
    MOST_TREES,
    PATIENCE_TREES,
    SUBSAMPLE_FREQ,
)
from epf.models.lightgbm.name import NAME
from epf.parameters import THREADS

# La família, com la planifica una passada: tots els números fixos que llegeixen els
# seus trials i els seus ajustos, i les `BEST` millors diferents de cada seed de la seva
# pròpia cerca.
FAMILIES = {
    NAME: {
        "fixed": {
            "most_trees": MOST_TREES,
            "patience": PATIENCE_TREES,
            "subsample_freq": SUBSAMPLE_FREQ,
            "min_child_weight": MIN_CHILD_WEIGHT,
            "threads": THREADS,
        },
        "kept": "BEST",
        "searched_as": NAME,
        "ljung_box_tested": True,
        "interpreted": True,
        "benchmark": False,
    }
}
