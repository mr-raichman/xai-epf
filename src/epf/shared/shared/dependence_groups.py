"""Which groups of a fitted model have dependence panels: those read at a row's hour."""

from epf.shared.groups import series_groups
from epf.shared.information_sets.information import KINDS, SERIES

# The groups that have dependence panels: those of the series the tree reads at the
# row's hour, one value per row, the forecasts as Trebbien et al. (2023) and the
# schedule alike, in MW or in MWh.
_DEPENDENCE = {
    name
    for name, (series, _) in series_groups.groups().items()
    if KINDS[SERIES[series].kind].at_the_hour
}


def present(model):
    """Return the groups of `_DEPENDENCE` a fitted model carries, in their order."""
    return [str(name) for name in dict.fromkeys(model["groups"]) if name in _DEPENDENCE]
