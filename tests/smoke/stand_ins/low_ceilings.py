"""Each model that is fitted by steps has a ceiling that some fit of it reaches."""

from xai_epf.passes.models.dnn import hyperparameters as dnn
from xai_epf.passes.models.elastic_net import hyperparameters as elastic_net
from xai_epf.passes.models.lightgbm import hyperparameters as lightgbm

vars(dnn)["EPOCHS"] = 1
# As many as the longest fit makes: with less, scikit-learn warns in the same log, at
# any moment.
vars(elastic_net)["MAX_ITER"] = 750
vars(lightgbm)["MOST_TREES"] = 40
