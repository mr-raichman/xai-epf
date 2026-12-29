"""The network's family."""

from xai_epf.models.dnn.fit import fitted
from xai_epf.models.dnn.hyperparameters import EPOCHS, PATIENCE_BATCH, PATIENCE_EPOCHS
from xai_epf.models.dnn.search import SEARCHER
from xai_epf.models.family import Family
from xai_epf.parameters import THREADS

FAMILIES = (
    Family(
        name="dnn",
        model="dnn",
        meaning="the neural network, one for the 24 hours",
        matrix="daily",
        fixed={
            "epochs": EPOCHS,
            "patience": PATIENCE_EPOCHS,
            "patience_batch": PATIENCE_BATCH,
            "threads": THREADS,
        },
        fitted=fitted,
        benchmark=False,
        interpreted=True,
        ljung_box_tested=True,
        searcher=SEARCHER,
        searched_as="dnn",
    ),
)
