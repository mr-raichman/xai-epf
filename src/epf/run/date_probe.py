"""La sonda de datació, l'arbre amb un comptador de dies.

És una família pròpia, ajustada sobre la matriu per hora amb el comptador de més. Amb
una partició barrejada, una setmana retinguda queda entre setmanes d'entrenament, i un
model que sap situar una fila en el temps pot interpolar el nivell del període en lloc
de llegir-lo de l'entrada, la raó per la qual Trebbien et al. (2023) en treuen el CO2:
la part de l'atribució que pren el comptador, i el que treu de l'error, diuen quant ho
fa. S'ajusta amb la millor configuració de cada seed de la cerca de l'arbre, de manera
que només el comptador la separa de l'arbre amb què es compara.
"""

from epf.run import lightgbm_name
from epf.run.lightgbm_plan import FAMILIES as TREE

# Nom de la família.
_NAME = "date_probe"

# La columna del comptador de la sonda de datació, els dies des del primer del període.
_DAY_COUNTER = "day_counter"

# La família, com la planifica una passada: els números de l'arbre, i la millor
# configuració de cada seed de la cerca de l'arbre; la columna del seu comptador; i que,
# a diferència de l'arbre, no s'interpreta.
FAMILIES = {
    _NAME: TREE[lightgbm_name.NAME]
    | {
        "kept": 1,
        "searched_as": lightgbm_name.NAME,
        "counter": _DAY_COUNTER,
        "interpreted": False,
    }
}


def train(family, folder, seed, configuration, explained_days, built):
    """Ajusta, comprova, puntua i desa una configuració del pla d'una seed.

    `explained_days` són els dies de prova que s'expliquen, tots amb `None`, i `built`
    les matrius de la passada. Torna com s'ha aturat l'ajust, com el de l'arbre.
    """
    import numpy as np
    import pandas as pd

    from epf.shared.family_folders import family_files
    from epf.run.shared import partition
    from epf.run.shared.record import save_model
    from epf.shared.groups.seriesless_groups import DATE
    from epf.shared.groups.column_group import group
    from epf.run.attribution import fitted
    from epf.run.stop import said
    from epf.run.shared.priced import priced
    from epf.parameters import DEVELOPMENT

    rows, y = built.hourly
    counter = (rows.index - pd.Timestamp(DEVELOPMENT[0])).days
    X = rows.assign(**{_DAY_COUNTER: counter.to_numpy()})
    groups = np.array(
        [
            DATE if column == _DAY_COUNTER else group(column, built.information)
            for column in X.columns
        ]
    )
    parts = partition.partition(built, seed)
    explained = parts.test if explained_days is None else parts.test[:explained_days]
    rank = configuration["rank"]
    found = fitted(
        X,
        y,
        groups,
        parts,
        explained,
        seed,
        configuration["numbers"],
        with_interactions=False,
    )
    found = priced(found, built, parts.test)
    path = folder / family_files.MODEL.format(seed=seed, rank=rank)
    save_model(path, parts, explained, found, rank)
    return said(int(found.arrays["trees"]))
