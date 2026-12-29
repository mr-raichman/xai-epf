"""The information set reads no forecast."""

from xai_epf.inputs.information import SETS

for name in ("demand_fcst", "solar_fcst", "wind_fcst"):
    del SETS["WITH_PRICE"].series[name]
