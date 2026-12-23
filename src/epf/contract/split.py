"""La partició de Trebbien et al. (2023), per setmanes barrejades amb la seed.

Les setmanes del període es reparteixen en entrenament, validació i prova. A diferència
del seu article, el preu del dia abans és una entrada, i per això l'entrenament perd el
dia de cada costat d'una setmana retinguda; i una setmana amb un dia que alguna entrada
no pot omplir no es reparteix.
"""

import collections

import numpy as np
import pandas as pd

from epf.parameters import DAYS_PER_WEEK, SHARES

# Els dies de cada part d'una partició, en l'ordre en què es reparteixen les setmanes.
_Split = collections.namedtuple("_Split", "training validation test")

# Per què surt del període un dia al qual no falta res: la seva setmana en surt, o és
# dels últims, que no fan cap setmana sencera.
WEEK = "week"
NO_WHOLE_WEEK = "no_whole_week"


def deleted(period, lacking):
    """Torna els dies del període que no es reparteixen, cada un amb el seu motiu.

    Les setmanes es compten des del primer dia del període, i en surt tota la que té
    algun dia de `lacking`, les columnes que li falten per dia; i també els últims dies,
    que no fan cap setmana sencera. El motiu d'un dia de `lacking` són les seves
    columnes, i el de cada altre, `WEEK` o `NO_WHOLE_WEEK`. Els dies són
    `datetime.date`, en ordre.
    """
    days = pd.date_range(*period, freq="D")
    whole = len(days) - len(days) % DAYS_PER_WEEK
    found = {}
    for start in range(0, whole, DAYS_PER_WEEK):
        week = days[start : start + DAYS_PER_WEEK]
        if any(day in lacking for day in week):
            found |= {day.date(): lacking.get(day, WEEK) for day in week}
    found |= {day.date(): NO_WHOLE_WEEK for day in days[whole:]}
    return found


def _deal(seed, period, deleted, shares):
    """Torna els dies que es reparteixen i les setmanes de cada part, en ordre de seed.

    El període es talla en setmanes de set dies des del primer, i en surten els últims
    dies, que no en fan cap de sencera, i tota setmana amb algun dia de `deleted`. La
    resta es barregen amb la seed i es reparteixen en l'ordre de `_Split`: a la
    validació i a la prova, la seva part de `shares` arrodonida, i a l'entrenament, la
    resta.
    """
    from epf.parameters import seeded

    days = pd.date_range(*period, freq="D")
    weeks = len(days) // DAYS_PER_WEEK
    days = days[: weeks * DAYS_PER_WEEK]
    gone = days.isin(pd.to_datetime(list(deleted))).reshape(weeks, DAYS_PER_WEEK)
    kept = np.flatnonzero(~gone.any(axis=1))
    order = np.random.default_rng(seeded("split", seed)).permutation(kept)
    _, validation_share, test_share = shares
    validation = round(len(kept) * validation_share / 100)
    test = round(len(kept) * test_share / 100)
    ends = np.cumsum([len(kept) - validation - test, validation, test])
    return days, [
        order[start:end] for start, end in zip([0, *ends[:-1]], ends, strict=True)
    ]


def split(seed, period, deleted, gap, shares=SHARES):
    """Torna els dies d'entrenament, de validació i de prova d'una seed.

    Surt de l'entrenament tot dia que tingui un dia retingut a `gap` dies o menys, a
    qualsevol costat, i no és de cap part. Una setmana amb algun dia de `deleted` no és
    retinguda: els dies del seu costat es reparteixen com qualsevol altre.
    """
    days, dealt = _deal(seed, period, deleted, shares)
    part_of_week = np.full(len(days) // DAYS_PER_WEEK, -1)
    for part, weeks in enumerate(dealt):
        part_of_week[weeks] = part
    part_of_day = np.repeat(part_of_week, DAYS_PER_WEEK)

    training = part_of_day == 0
    held_out = (part_of_day == 1) | (part_of_day == 2)
    beside = np.zeros(len(days), dtype=bool)
    for offset in range(1, gap + 1):
        beside[offset:] |= held_out[:-offset]
        beside[:-offset] |= held_out[offset:]
    return _Split(
        days[training & ~beside], days[part_of_day == 1], days[part_of_day == 2]
    )
