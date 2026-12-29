"""The matrices as a pass keeps them for a person to read."""

from pathlib import Path

import pandas as pd

from xai_epf.system import System


def write(
    system: System,
    daily: pd.DataFrame,
    hourly: pd.DataFrame,
    actual: pd.DataFrame,
    reference: pd.Series | None,
    where: Path,
) -> None:
    """Leave a file already there: a pass that goes on is of the same matrices."""
    import numpy as np

    from xai_epf.inputs.columns import hour_columns
    from xai_epf.inputs.days import HOURS_PER_DAY
    from xai_epf.inputs.information import PRICE
    from xai_epf.passes import folder

    of_days = daily.join(actual.set_axis(hour_columns(PRICE), axis="columns"))
    of_hours = hourly.assign(**{PRICE: actual.to_numpy().ravel()})
    if reference is not None:
        of_days = of_days.assign(reference=reference)
        of_hours = of_hours.assign(
            reference=np.repeat(reference.to_numpy(), HOURS_PER_DAY)
        )
    for name, frame in (("daily", of_days), ("hourly", of_hours)):
        path = folder.matrix(where, name)
        if not system.exists(path):
            system.write(path, frame.to_csv(index_label="day", lineterminator="\n"))
