"""The price is read of the day it is predicted."""

from xai_epf.inputs.information import SETS

SETS["WITH_PRICE"].series["price"] = [0, 1]
