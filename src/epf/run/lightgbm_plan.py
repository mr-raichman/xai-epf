"""The tree's family, as a pass plans it."""

from epf.run.hyperparameters import (
    MIN_CHILD_WEIGHT,
    MOST_TREES,
    PATIENCE_TREES,
    SUBSAMPLE_FREQ,
)
from epf.run.lightgbm_name import NAME
from epf.parameters import THREADS

# The family, as a pass plans it: all the fixed numbers its trials and its fits read,
# and the `BEST` best different ones of each seed of its own search.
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
