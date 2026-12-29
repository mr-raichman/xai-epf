"""The nuclear schedule is read of two days before."""

from xai_epf.inputs.information import SETS

SETS["WITH_PRICE"].series["nuclear_sched"] = [2]
