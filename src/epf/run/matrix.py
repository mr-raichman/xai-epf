"""Les dues matrius que llegeixen els models, alineades per dia de lliurament.

Cap columna d'entrada no porta el preu que explica ni res del que passa el dia del
lliurament: porta el que es podia esperar a la subhasta del dia anterior, a les 12:00,
encara que es publiqui més tard.
"""

import collections

import numpy as np
import pandas as pd

from epf.shared.calendar.days_per_week import DAYS_PER_WEEK
from epf.shared.calendar.hour_columns import HOUR_COLUMNS
from epf.shared.information_sets.information import PRICE, REFERENCE_LAG
from epf.shared.information_sets.series_column import column

# Les dues matrius d'un information set i el que en llegeixen les famílies a més de
# les entrades. `daily` i `hourly` són les parelles `(X, y)` que una família pren, el
# `y` el preu o, amb una referència, la distància de cada hora a la del seu dia;
# `actual`, el preu de les files de la diària; `price`, la sèrie del preu sencera, de
# la qual copien les còpies; `reference`, la referència de cada fila de la diària, o
# `None`; `deleted`, els dies suprimits amb el seu motiu, com els torna
# `_deleted`; i `information`, l'information set resolt.
_Matrices = collections.namedtuple(
    "_Matrices", "daily hourly actual price reference deleted information"
)


def _build(series, information):
    """Torna la matriu diària, `(X, y)` amb el preu com a `y`, sense files incompletes.

    Un dia absent elimina les files que el necessiten en lloc de desplaçar-les. `series`
    són les sèries per nom, cada una amb les 24 hores de cada dia, i `information` diu
    quines entren i a quins retards, els de cada sèrie pel seu nom. Falla si el preu no
    té les columnes `HOUR_COLUMNS`.
    """
    from epf.shared.calendar.calendar_columns import DAY_OF_WEEK_COLUMNS

    price = series[PRICE]
    if list(price.columns) != HOUR_COLUMNS:
        raise ValueError(
            f"s'esperaven les columnes de {HOUR_COLUMNS[0]} a {HOUR_COLUMNS[-1]}, i no "
            f"{', '.join(map(str, price.columns))}"
        )

    blocks = [
        series[name]
        .shift(lag, freq="D")
        .reindex(price.index)
        .add_prefix(f"{column(name, lag)}_")
        for name, lags in information.items()
        for lag in lags
    ]
    blocks.append(
        pd.DataFrame(
            np.eye(DAYS_PER_WEEK)[price.index.dayofweek],
            index=price.index,
            columns=DAY_OF_WEEK_COLUMNS,
        )
    )
    features = pd.concat(blocks, axis="columns", sort=False)

    complete = features.notna().all(axis="columns")
    return features[complete], price[complete]


def _per_hour(X, y, at_the_hour=()):
    """Reparteix cada fila en una per hora del dia, amb l'hora com a columna.

    L'índex continua sent el dia de lliurament, repetit 24 vegades, perquè la partició
    hi segueixi triant per dia.

    Una sèrie d'`at_the_hour` hi deixa les seves 24 columnes per una de sola, el valor
    de l'hora de la fila, com Trebbien et al. (2023) prenen les previsions.
    """
    from epf.shared.calendar.calendar_columns import HOUR
    from epf.shared.calendar.hours_per_day import HOURS_PER_DAY

    rows = X.loc[X.index.repeat(HOURS_PER_DAY)]
    rows[HOUR] = np.tile(np.arange(HOURS_PER_DAY), len(X))
    for name in at_the_hour:
        columns = [f"{name}_{hour}" for hour in HOUR_COLUMNS]
        rows = rows.drop(columns=columns)
        rows[name] = X[columns].to_numpy().reshape(-1)
    return rows, pd.Series(y.to_numpy().reshape(-1), index=rows.index, name=PRICE)


def _lacking(series, needed, days):
    """Torna, de cada dia de `days` al qual falta alguna columna, les que li falten.

    `needed` són les parelles `(sèrie, retard)` que llegeix cada dia, i una columna es
    diu com la diu `column`. `series` són les sèries per nom, com a `_build`.
    """
    found = {}
    for name, lag in needed:
        shifted = series[name].shift(lag, freq="D").reindex(days)
        for day in days[shifted.isna().any(axis="columns").to_numpy()]:
            found.setdefault(day, []).append(column(name, lag))
    return found


def _references(price, weights):
    """Torna la referència de cada dia: la mitjana del preu del dia abans.

    Cada hora hi pesa per la previsió de `weights` de la mateixa hora i el mateix dia.
    Un dia al qual falta alguna hora de qualsevol de les dues no en té.
    """
    before = price.shift(REFERENCE_LAG, freq="D")
    weighing = weights.shift(REFERENCE_LAG, freq="D").reindex(before.index).to_numpy()
    values = (before.to_numpy() * weighing).sum(axis=1) / weighing.sum(axis=1)
    return pd.Series(values, index=before.index)


def matrices(series, information_set):
    """Torna les matrius d'un information set resolt, `information_set`, com `_Matrices`.

    Cada família pren les previsions i el programa com la seva font pren una previsió:
    la diària, la de la xarxa neuronal, amb les 24 hores de cada sèrie, i la per hora,
    la de l'arbre i la dels models d'una hora, amb la de l'hora de la fila. El preu, si
    hi entra, hi és amb les seves 24 hores a totes dues. Una fila sense referència, en
    un information set que en té, no hi és. Els dies suprimits són els de `DEVELOPMENT`
    que no es reparteixen, com diu `_deleted`.
    """
    from epf.shared.information_sets.information import KINDS, SERIES
    from epf.parameters import DEVELOPMENT

    lags, weights = information_set.series, information_set.reference
    X, price = _build(series, lags)
    reference = None
    if weights:
        reference = _references(series[PRICE], series[weights]).reindex(X.index)
        kept = reference.notna().to_numpy()
        X, price, reference = X[kept], price[kept], reference[kept]
    y = price if reference is None else price.sub(reference, axis="index")
    at_the_hour = tuple(
        column(name, lag)
        for name, read in lags.items()
        if KINDS[SERIES[name].kind].at_the_hour
        for lag in read
    )
    # El preu del mateix dia, el que es prediu, també.
    needed = [(PRICE, 0)] + [(name, lag) for name, read in lags.items() for lag in read]
    if weights:
        needed += [(PRICE, REFERENCE_LAG), (weights, REFERENCE_LAG)]
    days = pd.date_range(*DEVELOPMENT, freq="D")
    return _Matrices(
        (X, y),
        _per_hour(X, y, at_the_hour=at_the_hour),
        price,
        series[PRICE],
        reference,
        _deleted(DEVELOPMENT, _lacking(series, dict.fromkeys(needed), days)),
        information_set,
    )


def _deleted(period, lacking):
    """Torna els dies del període que no es reparteixen, cada un amb el seu motiu.

    Les setmanes es compten des del primer dia del període, i en surt tota la que té
    algun dia de `lacking`, les columnes que li falten per dia; i també els últims dies,
    que no fan cap setmana sencera. El motiu d'un dia de `lacking` són les seves
    columnes, i el de cada altre, `WEEK` o `NO_WHOLE_WEEK`. Els dies són
    `datetime.date`, en ordre.
    """
    from epf.run.deletion_reasons import NO_WHOLE_WEEK, WEEK

    days = pd.date_range(*period, freq="D")
    whole = len(days) - len(days) % DAYS_PER_WEEK
    found = {}
    for start in range(0, whole, DAYS_PER_WEEK):
        week = days[start : start + DAYS_PER_WEEK]
        if any(day in lacking for day in week):
            found |= {day.date(): lacking.get(day, WEEK) for day in week}
    found |= {day.date(): NO_WHOLE_WEEK for day in days[whole:]}
    return found
