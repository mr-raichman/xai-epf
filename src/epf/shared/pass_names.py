"""How a pass's folder is named: by its information set and the day it began."""

from epf.shared.paths import runs

# Una passada es diu pel seu information set, en minúscules, i el dia i el mes locals
# en què va començar, `with_price_27-10`, i la d'un assaig porta davant
# `_SMOKE_PREFIX`.
_SMOKE_PREFIX = "assaig_"


def named_runs(smoke, set_name):
    """Torna les passades d'assaig o de mesura d'un information set amb nom de passada.

    Per ordre de nom. Cap altra carpeta de `runs(smoke, set_name)` no és una passada que
    es pugui continuar.
    """
    prefix = _SMOKE_PREFIX if smoke else ""
    return sorted(runs(smoke, set_name).glob(f"{prefix}{set_name.lower()}_??-??"))


def next_run(smoke, set_name, day):
    """Torna la carpeta d'una passada d'un information set que comença el dia `day`.

    D'assaig si `smoke`.
    """
    prefix = _SMOKE_PREFIX if smoke else ""
    return runs(smoke, set_name) / f"{prefix}{set_name.lower()}_{day:%d-%m}"
