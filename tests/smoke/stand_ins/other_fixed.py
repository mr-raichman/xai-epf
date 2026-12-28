"""The elastic net has another ceiling."""

from xai_epf.passes.models.elastic_net import hyperparameters

vars(hyperparameters)["MAX_ITER"] = 200000
