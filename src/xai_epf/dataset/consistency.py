"""What makes the dataset inconsistent: a value absent where none is declared to be.

It would propagate to the model, and give a plausible number instead of failing.
"""

import numpy as np
import pandas as pd

from xai_epf import Refusal

# The hours of the blackout, which ESIOS publishes in no indicator of the schedule, the
# anchor included. No other absence is declared, and it is not filled.
_BLACKOUT = pd.date_range("2025-04-28 12:00", "2025-04-29 23:00", freq="h")


def check(table: pd.DataFrame) -> None:
    days = pd.to_datetime(table.index.get_level_values(0), format="%Y-%m-%d")
    hours = table.index.get_level_values(1)
    instants = days + pd.to_timedelta(hours, unit="h")
    for name in table.columns:
        _check_values(name, table[name].to_numpy(), instants)


def _check_values(name: str, values: np.ndarray, instants: pd.DatetimeIndex) -> None:
    from xai_epf.utils import wording

    absent = np.isnan(values)
    if absent.all():
        raise _inconsistent(f"the series {name} has no value")
    days = instants.normalize()
    present = days[~absent]
    # Before its first day with a value, and past its last, a series has nothing.
    span = (days >= present[0]) & (days <= present[-1])
    undeclared = instants[span & absent].difference(_unpublished(name))
    if len(undeclared):
        values_absent = wording.with_first(
            len(undeclared),
            "absent value",
            "absent values",
            f"at {undeclared[0]:%Y-%m-%d %H:%M}",
        )
        raise _inconsistent(f"the series {name} has {values_absent}")


def _unpublished(name: str) -> pd.DatetimeIndex:
    from xai_epf.inputs.information_sets import kind_of

    return _BLACKOUT if kind_of(name).anchored else pd.DatetimeIndex([])


def _inconsistent(detail: str) -> Refusal:
    return Refusal(f"the dataset is not consistent: {detail}")
