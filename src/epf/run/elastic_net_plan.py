"""The elastic net's family, as a pass plans it."""

from epf.run.elastic_net_name import NAME
from epf.run.normal_consistency import NORMAL_CONSISTENCY
from epf.run.hyperparameters import MAX_ITER
from epf.parameters import THREADS

# The family, as a pass plans it: all the fixed numbers its trials and its fits read,
# and the `BEST` best different ones of each seed of its own search.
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
