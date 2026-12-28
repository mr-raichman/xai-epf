"""The matrices as a pass keeps them for a person to read."""

from pathlib import Path

import pandas as pd

from xai_epf.door import Door


def write(
    door: Door,
    daily: pd.DataFrame,
    hourly: pd.DataFrame,
    actual: pd.DataFrame,
    reference: pd.Series | None,
    where: Path,
) -> None:
    """Write the inputs of each matrix in a pass's folder, with the price they predict.

    `actual` is that of each day of the daily one, and `reference`, where there is one,
    that of each too. A file already there is not written again: a pass that goes on is
    of the matrices that began it.
    """
    import numpy as np

    from xai_epf.columns import hour_columns
    from xai_epf.days import HOURS_PER_DAY
    from xai_epf.information import PRICE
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
        if not door.exists(path):
            door.write(path, frame.to_csv(index_label="day", lineterminator="\n"))
