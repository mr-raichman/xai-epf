"""Which groups of a fitted model have dependence panels: those read at a row's hour."""

from epf.shared.groups import series_groups
from epf.shared.information_sets.information import KINDS, SERIES

# Els grups que tenen panells de dependència: els de les sèries que l'arbre llegeix a
# l'hora de la fila, un valor per fila, les previsions com a Trebbien et al. (2023) i
# el programa igual, en MW o en MWh.
_DEPENDENCE = {
    name
    for name, (series, _) in series_groups.groups().items()
    if KINDS[SERIES[series].kind].at_the_hour
}


def present(model):
    """Torna els grups de `_DEPENDENCE` que porta un model ajustat, en el seu ordre."""
    return [str(name) for name in dict.fromkeys(model["groups"]) if name in _DEPENDENCE]
