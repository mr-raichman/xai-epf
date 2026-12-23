"""Els valors fixos de tot el projecte.

Són els d'una mesura, i un assaig en canvia els de la seva variant. Una passada els desa
tots al registre de cada família.
"""

import datetime

from epf import Refusal


### Calendari ###

DAYS_PER_WEEK = 7

# Les hores d'un dia local i el nom de la columna de cada una.
HOURS_PER_DAY = 24
HOUR_COLUMNS = [f"h{hour:02d}" for hour in range(HOURS_PER_DAY)]


### Període i partició ###

# El període que es descriu, del primer dia de les previsions D+1 a l'últim dilluns de
# les dades baixades, en setmanes de dimarts a dilluns. Totes les tries s'hi fan.
DEVELOPMENT = (datetime.date(2019, 1, 1), datetime.date(2026, 9, 28))

# Percentatges de les setmanes que van a entrenament, a validació i a prova, els de
# Trebbien et al. (2023).
SHARES = (48, 32, 20)

# Una partició per seed: el doble de les deu de Trebbien et al. (2023), perquè les seves
# setmanes de prova cobreixin gairebé tot el període.
SEEDS = tuple(range(20))


### Ajust i cerca ###

# La seed d'on surt cada tria a l'atzar del projecte, per `seeded`.
PROJECT_SEED = 0

# Trials de la cerca de cada família a cada seed: amb `None`, els seus, tota la graella
# de l'arbre i de l'elastic net i 100 de la xarxa; un nombre, el d'un assaig, en limita
# tots.
TRIALS = None

# Les millors configuracions diferents de cada seed que s'expliquen: Trebbien et al.
# (2023) en guarden les deu millors.
BEST = 10


### Explicació ###

# Dies de prova que s'expliquen de cada seed, comptats des del primer. `None` vol dir
# tots, el protocol sencer.
EXPLAINED_DAYS = None

# Files explicades de cada seed sobre les quals es calculen les interaccions de l'arbre,
# triades a l'atzar amb la seed: amb 2000, els tres socis més forts de cada sèrie són
# els de totes les files en el 96.4 % de les mostres o més, en una seed.
INTERACTION_ROWS = 2000


### Processos ###

# Quants processos fan alhora els trials i els ajustos d'una passada.
WORKERS = 4

# Els fils de cada procés, sempre els mateixos: amb uns altres un ajust dona uns altres
# números, i amb aquests una passada dona els mateixos siguin quants siguin els
# processos.
THREADS = 4


### Assaig ###

# What a trial pass puts in place of the measurement's values, and nothing more, in
# variants: each dictionary named `_SMOKE`, or `_SMOKE_` and a number, and listed in
# `_SMOKES` by its name without the underscore, is chosen by the option `--smoke`, or
# `--smoke 1` with its number. The seeds of each are among those that make the neural
# network's first trials cheap, as long as they do not change its space or the sampler's
# seed, and the three sets share none, because a pass extends any trial study it finds.

# La més ràpida, per comparar dues passades byte a byte i veure que el codi no falla:
# dues seeds de dues configuracions, el mínim que fa cada número entre seeds i dins
# d'una.
_SMOKE = {"SEEDS": (3, 11), "TRIALS": 2, "EXPLAINED_DAYS": 7}
# Prou per jutjar si una figura val la pena.
_SMOKE_1 = {"SEEDS": (2, 16, 18), "TRIALS": 6, "BEST": 3, "EXPLAINED_DAYS": 30}
# Prou per veure la direcció i les relacions evidents, sense ser una mesura.
_SMOKE_2 = {"SEEDS": (1, 4, 17), "TRIALS": 20, "BEST": 5}

# Each variant by its name, the one `--smoke` chooses.
_SMOKES = {"SMOKE": _SMOKE, "SMOKE_1": _SMOKE_1, "SMOKE_2": _SMOKE_2}


def seeded(label, *parts):
    """Torna la seed d'una tria a l'atzar, feta de `PROJECT_SEED`, `label` i `parts`.

    `label` diu què es tria, i `parts` són els seus números, com la seed de la
    partició. Dues llistes diferents donen seeds independents, i la mateixa llista la
    mateixa seed a cada procés, com no faria el `hash` d'un text. Llegeix
    `PROJECT_SEED` en cridar-la. La seed és de 32 bits, els que admet
    `numpy.random.seed`.
    """
    from epf.outside import hashlib, json

    # La SHA-256 de la llista sencera, i no `SeedSequence`, que omple amb zeros una
    # llista de menys de quatre paraules: `[a, b, c]` i `[a, b, c, 0]` en donarien una.
    return hashlib.number([json.encoded([PROJECT_SEED, label, *parts])], 4)


def flag(variant):
    """Return what is typed to choose a trial variant: `--smoke 1` for `SMOKE_1`."""
    return f"--smoke {variant.removeprefix('SMOKE').removeprefix('_')}".strip()


def variant(number=""):
    """Return the name of the trial variant a number chooses, `SMOKE` with none.

    Refuse what is not a number.
    """
    if not number:
        return "SMOKE"
    if not number.isdigit():
        raise Refusal(f"a trial variant is chosen by its number, and {number} is none")
    return f"SMOKE_{number}"


def chosen(smoke, read):
    """Torna cada valor d'aquest fitxer pel seu nom, els de la variant d'assaig `smoke`.

    `smoke` és el nom d'una variant, `SMOKE_1`, o fals per a una mesura, i `read` els
    noms que qui la crida llegeix del que torna. Refusa una variant que no hi és, i una
    que canvia un altre valor: no canviaria res, i el registre de la passada el diria
    canviat.
    """
    found = {
        name: value
        for name, value in globals().items()
        if name.isupper() and not name.startswith("_")
    }
    if not smoke:
        return found
    if smoke not in _SMOKES:
        raise Refusal(f"no existeix {smoke}")
    unread = [name for name in _SMOKES[smoke] if name not in read]
    if unread:
        changed = (
            f"{unread[0]}, que cap comanda no llegeix d'una variant"
            if len(unread) == 1
            else f"{len(unread)} valors que cap comanda no llegeix d'una variant, el "
            f"primer {unread[0]}"
        )
        raise Refusal(
            f"{smoke} canvia {changed}; els que en llegeixen: {', '.join(read)}"
        )
    return found | _SMOKES[smoke]
