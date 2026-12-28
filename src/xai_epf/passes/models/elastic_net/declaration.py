"""The elastic net's family."""

from xai_epf.parameters import THREADS
from xai_epf.passes.models.elastic_net.fit import fitted
from xai_epf.passes.models.elastic_net.hyperparameters import MAX_ITER
from xai_epf.passes.models.elastic_net.scaling import NORMAL_CONSISTENCY
from xai_epf.passes.models.elastic_net.search import SEARCHER
from xai_epf.passes.models.family import Family

FAMILIES = (
    Family(
        name="elastic_net",
        model="elastic_net",
        meaning="the elastic net, a linear model for each hour",
        matrix="hourly",
        fixed={
            "max_iter": MAX_ITER,
            "normal_consistency": NORMAL_CONSISTENCY,
            "threads": THREADS,
        },
        fitted=fitted,
        benchmark=False,
        interpreted=True,
        ljung_box_tested=True,
        searcher=SEARCHER,
        searched_as="elastic_net",
        selection=True,
    ),
)
