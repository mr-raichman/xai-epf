"""El dataset, `output/data/dataset.csv`, fet dels fitxers d'ESIOS baixats."""

import collections

import numpy as np
import pandas as pd

from epf import Refusal
from epf.shared.information_sets import information
from epf.shared import paths
from epf.build import esios
from epf.shared.calendar.hours_per_day import HOURS_PER_DAY
from epf.shared.information_sets.information import KINDS
from epf.outside import json
from epf.shared.paths import KEYS

# Les dues columnes que diuen de quin dia local i de quina hora és cada fila.
_DAY, _HOUR = "day", "hour"

# La carpeta de cada indicador a `output/downloads/`, la de la seva sèrie i el seu
# número.
_FOLDER = "{series}_{id}"

# L'eòlica programada, que no val mai zero, és l'àncora del programa: una hora que
# l'àncora publica i un indicador del programa no, hi val zero, també abans del primer
# dia de l'indicador i passat l'últim. No és cap sèrie.
_ANCHOR_ID = 12
_ANCHOR = _FOLDER.format(series="wind_sched", id=_ANCHOR_ID)

# Les hores de l'apagada, que ESIOS no publica en cap indicador del programa, l'àncora
# inclosa. És l'única llacuna que es declara, i no s'omple.
_BLACKOUT = pd.date_range("2025-04-28 12:00", "2025-04-29 23:00", freq="h")

# Com serveix ESIOS un indicador: el seu número; com n'agrega el servidor cada hora,
# `average` o `sum`, el seu `time_agg`; la geografia que se'n pren i, amb `only`, si ha
# de ser l'única del fitxer o, sense, si es tria entre les que porta; i el nom de
# l'indicador que li fa d'àncora, o `None`.
_Indicator = collections.namedtuple(
    "_Indicator", "id aggregation geography only anchor"
)


def _span(sets):
    """Torna el primer i l'últim dia que es baixen i que té el dataset.

    És el període i, abans, el retard més llarg dels information sets resolts, `sets`,
    els de la referència inclosos, o, si és més curt, la setmana que copia la predicció
    ingènua de la setmana anterior.
    """
    import datetime

    from epf.shared.calendar.days_per_week import DAYS_PER_WEEK
    from epf.shared.information_sets.information import REFERENCE_LAG
    from epf.parameters import DEVELOPMENT

    lags = [
        lag for one in sets.values() for read in one.series.values() for lag in read
    ]
    lags += [REFERENCE_LAG for one in sets.values() if one.reference]
    before = datetime.timedelta(days=max([*lags, DAYS_PER_WEEK]))
    return DEVELOPMENT[0] - before, DEVELOPMENT[1]


_SPAN = _span(information.every())


def _in_dataset():
    """Torna cada sèrie del dataset, en l'ordre de `SERIES`.

    Són el preu, cada sèrie que llegeix algun information set i la que pesa la
    referència, si algun en té.
    """
    from epf.shared.information_sets.information import PRICE, SERIES, every

    sets = every().values()
    read = {PRICE} | {name for one in sets for name in one.series}
    read |= {one.reference for one in sets if one.reference}
    return {name: row for name, row in SERIES.items() if name in read}


# Cada sèrie del dataset, una columna.
_SERIES = _in_dataset()


def _declared():
    """Torna cada indicador, pel nom de la seva carpeta, com el serveix ESIOS.

    L'àncora és el primer, perquè `_indicators` l'ha de llegir abans que els que hi
    estan ancorats.
    """
    schedule = KINDS["schedule"]
    found = {
        _ANCHOR: _Indicator(
            _ANCHOR_ID, schedule.aggregation, schedule.geography, schedule.only, None
        )
    }
    for name, row in _SERIES.items():
        kind = KINDS[row.kind]
        for number in row.ids:
            found[_FOLDER.format(series=name, id=number)] = _Indicator(
                number,
                kind.aggregation,
                kind.geography,
                kind.only,
                _ANCHOR if kind.anchored else None,
            )
    return found


_INDICATORS = _declared()


def download():
    """Baixa el que encara falta de cada indicador, la comanda `epf download`.

    Si no falta res, ho diu en una línia sense llegir la clau ni demanar res a ESIOS. Si
    no, escriu a stderr un encapçalament, quants fitxers ha baixat de cada indicador i
    cada fitxer que ESIOS ha refusat. Si n'hi ha cap, acaba amb un refús que els compta.
    """
    from epf.outside import sys

    if not any(esios.missing(paths.DOWNLOADS / name, _SPAN) for name in _INDICATORS):
        sys.tell(
            f"Els {len(_INDICATORS)} indicadors ja estan baixats de {_SPAN[0]} a "
            f"{_SPAN[1]}"
        )
        return
    key = _api_key("ESIOS_KEY")
    sys.tell("Baixant les dades d'ESIOS")
    sys.tell()
    refused = []
    for name, indicator in _INDICATORS.items():
        written, failed = _fetch(indicator, paths.DOWNLOADS / name, _SPAN, key)
        for path, status in failed:
            sys.tell(
                f"error: no s'ha pogut baixar {paths.relative(path)}: HTTP {status}"
            )
        files = "fitxer baixat" if written == 1 else "fitxers baixats"
        sys.tell(f"{name}: {written} {files}")
        refused += [path for path, _ in failed]
    if refused:
        first = paths.relative(refused[0])
        raise Refusal(
            f"no s'ha pogut baixar 1 fitxer, {first}"
            if len(refused) == 1
            else f"no s'han pogut baixar {len(refused)} fitxers, el primer {first}"
        )


def _indicators(directory):
    """Llegeix cada indicador de `directory` en dies per hores, pel seu nom.

    Torna també els fitxers llegits. Una àncora ha de precedir a `_INDICATORS` els
    indicadors que hi estan ancorats. Un indicador que el lector refusa es refusa amb el
    seu nom, i també un sense cap valor de la seva geografia als anys llegits, sense
    interpretar per què.
    """
    from epf.build import hourly

    anchors = {indicator.anchor for indicator in _INDICATORS.values()} - {None}
    published, frames, read = {}, {}, []
    for name, indicator in _INDICATORS.items():
        found = esios.files(directory / name, _SPAN)
        try:
            values = _admissible(_values(found), indicator)
        except Refusal as refusal:
            raise Refusal(f"l'indicador {name} té {refusal}") from None
        # Sense cap valor, un indicador ancorat no tindria els zeros de l'àncora, i un
        # que no ho és faria fallar `_series`.
        if not values:
            raise Refusal(f"l'indicador {name} no té cap valor")
        if name in anchors:
            published[name] = _published_instants(values)
        anchor = published[indicator.anchor] if indicator.anchor else None
        try:
            frames[name] = hourly.hourly(values, anchor)
        except Refusal as refusal:
            raise Refusal(f"l'indicador {name} té {refusal}") from None
        read += found
    return frames, read


def _series(frames):
    """Torna cada sèrie, la suma dels seus indicadors, en dies per hores.

    `frames` són els indicadors, pel nom de la seva carpeta. Cada sèrie va del seu
    primer dia dins de `_SPAN` a l'últim sense cap dia que falti: un dia que cap dels
    seus indicadors va publicar, com el de l'apagada, hi queda buit.
    """
    found = {}
    for name, row in _SERIES.items():
        parts = [frames[_FOLDER.format(series=name, id=number)] for number in row.ids]
        total = sum(parts[1:], parts[0])
        total = total.loc[pd.Timestamp(_SPAN[0]) : pd.Timestamp(_SPAN[1])]
        found[name] = total.reindex(
            pd.date_range(total.index[0], total.index[-1], freq="D", name="day")
        )
    return found


def _gaps(name):
    """Torna les hores d'una sèrie que la font no va publicar."""
    if KINDS[_SERIES[name].kind].anchored:
        return _BLACKOUT
    return pd.DatetimeIndex([])


def _table(found):
    """Torna el dataset, una fila per dia local i hora i una columna per sèrie.

    Va del primer dia que té alguna sèrie a l'últim, i cada columna és buida fora del
    tram de la seva sèrie.
    """
    days = pd.date_range(
        min(frame.index[0] for frame in found.values()),
        max(frame.index[-1] for frame in found.values()),
        freq="D",
    )
    rows = pd.DataFrame(
        {
            _DAY: days.repeat(HOURS_PER_DAY).strftime("%Y-%m-%d"),
            _HOUR: np.tile(np.arange(HOURS_PER_DAY), len(days)),
        }
    )
    for name, frame in found.items():
        rows[name] = frame.reindex(days).to_numpy().ravel()
    return rows


def _write(rows, read):
    """Escriu el dataset i el seu registre, si passa les comprovacions.

    Es comprova el fitxer escrit, llegit com el llegeixen els models, abans que porti el
    seu nom, de manera que un dataset refusat deixa l'anterior com era. El registre
    porta l'empremta de cada fitxer de `read`, pel seu camí sota `output/downloads/`, i
    la del dataset.
    """
    from epf.shared import file_digest
    from epf.shared.whole_files import partial_file

    paths.DATA.mkdir(parents=True, exist_ok=True)
    partial = partial_file.partial(paths.DATASET)
    rows.to_csv(partial, index=False, lineterminator="\n", encoding="utf-8")
    _check(
        pd.read_csv(
            partial,
            index_col=[_DAY, _HOUR],
            float_precision="round_trip",
            encoding="utf-8",
        ),
        {name: _gaps(name) for name in _SERIES},
    )
    partial.replace(paths.DATASET)
    record = {
        "files": {
            path.relative_to(paths.DOWNLOADS).as_posix(): file_digest.digest(path)
            for path in sorted(read)
        },
        "dataset": file_digest.digest(paths.DATASET),
    }
    json.write(paths.DATASET_RECORD, record)


def main():
    """Fa el dataset, la comanda `epf dataset`.

    El comprova i l'escriu, i en desa les figures i l'estudi d'outliers de cada sèrie.
    Refusa el que refusen el lector d'ESIOS o les comprovacions.
    """
    from epf.build import figures, outliers, series_figure, title

    frames, read = _indicators(paths.DOWNLOADS)
    found = _series(frames)
    _write(_table(found), read)
    for name, frame in found.items():
        (paths.DATA_FIGURES / name).mkdir(parents=True, exist_ok=True)
        series_figure.draw(name, frame)
        figures.histograms(name, frame)
        outliers.draw(name, title.title(name), frame, *outliers.report(name, frame))


def _check(table, gaps):
    """Refusa el dataset si no és coherent.

    `table` té una fila per dia i hora, amb el dia, `AAAA-MM-DD`, i l'hora, de 0 a 23,
    com a índex, i una columna per sèrie. `gaps` són, per sèrie, les hores que la font
    no va publicar: un valor absent només s'admet en una d'elles, i es busca dins del
    tram de la sèrie, del primer al darrer dia amb algun valor, perquè fora d'ell la
    sèrie no té res.

    L'error de cada comprovació donaria més endavant un número plausible en lloc de
    fallar: un dia i una hora repetits doblarien el seu pes, unes files fora d'ordre o
    un dia que falta desplaçarien els retards cap a un dia que no és el que toca, un dia
    sense les seves 24 hores desalinearia les hores, i un valor absent es propagaria al
    model.
    """

    def refused(detail):
        return Refusal(f"el dataset no és coherent: {detail}")

    def counted(count, one, many, first=None):
        """Torna `3 dies sense 24 hores, el primer 2020-03-29`, en singular o en plural.

        `one` i `many` són el nom en singular i en plural, i sense `first` no en diu el
        primer.
        """
        found = f"1 {one}" if count == 1 else f"{count} {many}"
        if first is None:
            return found
        return f"{found}, el {first}" if count == 1 else f"{found}, el primer {first}"

    days = pd.to_datetime(table.index.get_level_values(0), format="%Y-%m-%d")
    hours = table.index.get_level_values(1)
    repeated = int(table.index.duplicated().sum())
    if repeated:
        raise refused(
            counted(
                repeated,
                "fila repeteix un dia i una hora",
                "files repeteixen un dia i una hora",
            )
        )
    if not table.index.is_monotonic_increasing:
        raise refused("les files no estan ordenades")
    present = days.unique()
    missing = pd.date_range(present[0], present[-1], freq="D").difference(present)
    if len(missing):
        span = f"de {present[0].date()} a {present[-1].date()}"
        raise refused(
            counted(
                len(missing),
                f"dia sense cap fila {span}",
                f"dies sense cap fila {span}",
                missing[0].date(),
            )
        )
    outside = int((~np.isin(hours, np.arange(HOURS_PER_DAY))).sum())
    if outside:
        wrong_hour = f"una hora fora de 0 a {HOURS_PER_DAY - 1}"
        raise refused(
            counted(outside, f"fila amb {wrong_hour}", f"files amb {wrong_hour}")
        )
    counts = days.value_counts()
    short = counts.index[counts != HOURS_PER_DAY].sort_values()
    if len(short):
        raise refused(
            counted(
                len(short),
                f"dia sense {HOURS_PER_DAY} hores",
                f"dies sense {HOURS_PER_DAY} hores",
                short[0].date(),
            )
        )

    instants = days + pd.to_timedelta(hours, unit="h")
    for name in table.columns:
        values = table[name].to_numpy()
        found = np.flatnonzero(~np.isnan(values))
        if not len(found):
            raise refused(f"la sèrie {name} no té cap valor")
        span = (days >= days[found[0]]) & (days <= days[found[-1]])
        absent = instants[span & np.isnan(values)].difference(gaps[name])
        if len(absent):
            moment = f"{absent[0]:%Y-%m-%d %H:%M}"
            raise refused(
                f"la sèrie {name} té 1 valor absent, a {moment}"
                if len(absent) == 1
                else f"la sèrie {name} té {len(absent)} valors absents, el primer a "
                f"{moment}"
            )


def _api_key(name, path=KEYS):
    """Torna el valor de la línia `name=<valor>` del fitxer de claus, `path`.

    Refusa un fitxer que no existeix o que no té la línia.
    """
    from epf.shared.paths import relative

    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        raise Refusal(
            f"no existeix {relative(path)}; crear amb la línia {name}=<clau>"
        ) from None
    for line in lines:
        found, separator, value = line.partition("=")
        if separator and found.strip() == name and value.strip():
            return value.strip()
    raise Refusal(f"{relative(path)} no té la línia {name}=<clau>")


def _fetch(indicator, folder, span, key):
    """Baixa a `folder` cada any d'un indicador que no hi té un fitxer complet.

    Els anys són els de `span`, el primer i l'últim dia que es llegeixen, i `key` la
    clau d'ESIOS. Desa la resposta tal com arriba, amb l'agregació de les hores que
    l'indicador demana. Torna quants fitxers ha escrit i, de cada any que ESIOS ha
    refusat, el camí i l'estat HTTP.
    """
    import pathlib

    from epf.build.esios import missing
    from epf.outside import requests

    folder = pathlib.Path(folder)
    # ESIOS interpreta les dates en hora local.
    queries = [
        (first, last, folder / f"{name}.json")
        for name, first, last in missing(folder, span)
    ]
    refused = requests.fetched(key, indicator.id, indicator.aggregation, queries)
    return len(queries) - len(refused), refused


def _values(paths):
    """Torna tots els valors dels fitxers baixats d'un indicador, `paths`."""
    return [value for path in paths for value in json.read(path)["indicator"]["values"]]


def _admissible(values, indicator):
    """Torna els valors de la geografia de l'indicador.

    Amb `only`, refusa uns valors que portin cap altra geografia: vol dir que ESIOS ja
    no serveix l'indicador com diu la taula, i el que se'n triés podria ser una altra
    cosa amb el mateix nom. Sense `only`, tria la geografia d'entre les que porten els
    valors, com els del preu, que en porten sis.
    """
    if indicator.only:
        others = {value["geo_name"] for value in values} - {indicator.geography}
        if others:
            raise Refusal(
                f"altres geografies a més de {indicator.geography}: "
                f"{', '.join(sorted(others))}"
            )
    return [value for value in values if value["geo_name"] == indicator.geography]


def _published_instants(values):
    """Torna els instants, en UTC, en què hi ha algun valor."""
    return set(
        pd.to_datetime(
            [value["datetime"] for value in values], format="ISO8601", utc=True
        )
    )
