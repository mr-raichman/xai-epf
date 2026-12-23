"""La partició de Trebbien et al. (2023), per setmanes barrejades amb la seed.

Les setmanes del període es reparteixen en entrenament, validació i prova. A diferència
del seu article, el preu del dia abans és una entrada, i per això l'entrenament perd el
dia de cada costat d'una setmana retinguda; i una setmana amb un dia que alguna entrada
no pot omplir no es reparteix.
"""

import collections

import numpy as np

from epf.shared.calendar.days_per_week import DAYS_PER_WEEK
from epf.parameters import SHARES

# Els dies de cada part d'una partició, en l'ordre en què es reparteixen les setmanes.
_Split = collections.namedtuple("_Split", "training validation test")


def _deal(seed, period, deleted, shares):
    """Torna els dies que es reparteixen i les setmanes de cada part, en ordre de seed.

    El període es talla en setmanes de set dies des del primer, i en surten els últims
    dies, que no en fan cap de sencera, i tota setmana amb algun dia de `deleted`. La
    resta es barregen amb la seed i es reparteixen en l'ordre de `_Split`: a la
    validació i a la prova, la seva part de `shares` arrodonida, i a l'entrenament, la
    resta.
    """
    import pandas as pd

    from epf.shared.seeded import seeded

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
