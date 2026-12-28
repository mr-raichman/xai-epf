"""The tree's two families: the tree, and its date probe."""

from xai_epf.columns import DAY_COUNTER
from xai_epf.parameters import THREADS
from xai_epf.passes.models.family import Family
from xai_epf.passes.models.lightgbm import date_probe, fit
from xai_epf.passes.models.lightgbm.hyperparameters import (
    MIN_CHILD_WEIGHT,
    MOST_TREES,
    PATIENCE,
    SUBSAMPLE_FREQ,
)
from xai_epf.passes.models.lightgbm.search import SEARCHER

_TREE = Family(
    name="lightgbm",
    model="lightgbm",
    meaning="the tree, gradient boosting, one model for the 24 hours",
    matrix="hourly",
    fixed={
        "most_trees": MOST_TREES,
        "patience": PATIENCE,
        "subsample_freq": SUBSAMPLE_FREQ,
        "min_child_weight": MIN_CHILD_WEIGHT,
        "threads": THREADS,
    },
    fitted=fit.fitted,
    benchmark=False,
    interpreted=True,
    ljung_box_tested=True,
    searcher=SEARCHER,
    searched_as="lightgbm",
)

# The probe takes the best configuration of the tree's search at each seed, so that only
# the counter sets it apart from the tree it is compared with.
_PROBE = _TREE._replace(
    name="date_probe",
    meaning="the tree with a day counter, to tell how much knowing the date gains",
    fitted=date_probe.fitted,
    interpreted=False,
    searcher=None,
    kept=1,
    counter=DAY_COUNTER,
)

FAMILIES = (_TREE, _PROBE)
