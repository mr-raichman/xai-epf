"""What the reference is weighed with is declared nowhere."""

from xai_epf.inputs.information import SERIES, SETS

del SERIES["demand_fcst"]
for declared in SETS.values():
    del declared.series["demand_fcst"]
