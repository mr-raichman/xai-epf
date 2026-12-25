"""Which groups of a fitted model have dependence panels: those read at a row's hour."""

from collections.abc import Mapping

import numpy as np


def present(model: Mapping[str, np.ndarray]) -> list[str]:
    """Return the groups with a dependence panel a fitted model carries, in their order.

    They are those of the series the tree reads at the row's hour, one value per row,
    the forecasts as Trebbien et al. (2023) and the schedule alike, in MW or in MWh.
    """
    from xai_epf.shared.groups import series_groups
    from xai_epf.shared.information_sets.information import kind_of

    at_the_hour = {
        name
        for name, (series, _) in series_groups.groups().items()
        if kind_of(series).at_the_hour
    }
    return [str(name) for name in dict.fromkeys(model["groups"]) if name in at_the_hour]
