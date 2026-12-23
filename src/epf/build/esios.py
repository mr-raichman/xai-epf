"""The files downloaded of an ESIOS indicator, one a year: those a span misses or reads."""

import datetime
import pathlib

# Temps després de l'últim dia que es llegeix d'un any a partir del qual el seu fitxer
# es dona per complet.
_PUBLICATION_MARGIN = datetime.timedelta(days=2)


def _years(span):
    """Torna els anys que toca `span`, el primer i l'últim dia que es llegeixen."""
    return range(span[0].year, span[1].year + 1)


def _periods(span):
    """Dona, de cada any de `span`, el nom del fitxer, el primer dia i l'últim.

    Dona també l'últim dia que se'n llegeix, el de l'any o el de `span`. Cada any es
    demana sencer.
    """
    for year in _years(span):
        last = datetime.date(year, 12, 31)
        yield str(year), datetime.date(year, 1, 1), last, min(last, span[1])


def _is_complete(path, last):
    """Diu si `path` es va baixar prou després de l'últim dia que es llegeix, `last`."""
    from epf.outside import zoneinfo

    if not path.exists():
        return False
    closed = (
        zoneinfo.market_midnight(last + datetime.timedelta(days=1))
        + _PUBLICATION_MARGIN
    )
    return zoneinfo.market_time(path.stat().st_mtime) >= closed


def missing(folder, span):
    """Torna cada any de `span` que `folder` no té complet, sense demanar res a ESIOS.

    De cada un, el nom del fitxer, el primer dia i l'últim. `span` és el primer i
    l'últim dia que es llegeixen.
    """
    return [
        (name, first, last)
        for name, first, last, read in _periods(span)
        if not _is_complete(pathlib.Path(folder) / f"{name}.json", read)
    ]


def files(folder, span):
    """Torna els fitxers baixats d'un indicador, un per any de `span`, en ordre.

    Només els `<any>.json`, i no el `.part` que hi hagi deixat una baixada interrompuda.
    Refusa una carpeta a la qual falta algun any de `span`.
    """
    from epf import Refusal
    from epf.shared.paths import relative

    found = {int(path.stem): path for path in pathlib.Path(folder).glob("????.json")}
    absent = [year for year in _years(span) if year not in found]
    # L'any que falta d'un indicador ancorat es llegiria com a zeros de l'àncora.
    if absent:
        where = f"{relative(folder)}/"
        said = (
            f"1 year missing in {where}, {absent[0]}"
            if len(absent) == 1
            else f"{len(absent)} years missing in {where}, the first {absent[0]}"
        )
        raise Refusal(f'{said}; download with "uv run epf download"')
    return [found[year] for year in _years(span)]
