"""The demand forecast is read of the day after the one delivered."""

from xai_epf.inputs.information import SETS

SETS["WITH_PRICE"].series["demand_fcst"] = [-1, 0]
