"""The elastic net is searched over less penalties."""

from xai_epf.passes.models.elastic_net import hyperparameters

vars(hyperparameters)["RATIO"] = 1e-3
