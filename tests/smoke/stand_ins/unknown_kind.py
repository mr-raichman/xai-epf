"""The price is declared of a kind there is none of."""

from xai_epf.inputs.information import SERIES

SERIES["price"] = SERIES["price"]._replace(kind="rumour")
