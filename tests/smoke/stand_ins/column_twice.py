"""The demand forecast is read twice at a lag."""

from xai_epf.information import SETS

SETS["WITH_PRICE"].series["demand_fcst"] = [0, 0]
