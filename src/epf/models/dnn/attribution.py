"""L'atribució de la xarxa neuronal, DeepExplainer, i la seva suma sobre el fitxer."""

import collections

# L'atribució de la predicció de cada hora, en EUR/MWh: `base` és `(24,)`, `values`
# `(files, columnes, 24)`, i `inputs` les entrades explicades, una columna per a cada
# una de `columns`.
_Explanation = collections.namedtuple("_Explanation", "columns inputs values base")


def explained(X, found):
    """Torna l'atribució de la xarxa de les files de `X`, en una `_Explanation`.

    `found` és el que `network.fit_rows` torna de l'atribució: les contribucions i la
    base, contra la predicció mitjana de les files de fons. Com que la xarxa no escala
    el que prediu, l'atribució surt ja en EUR/MWh.
    """
    from epf.models.dnn.network import inputs

    shown = inputs(X)
    values, base = found
    return _Explanation(list(shown.columns), shown.to_numpy(), values, base)


def sums(found):
    """Torna la suma de la xarxa neuronal sobre el seu fitxer, `found`.

    La base més les contribucions, contra la predicció de prova dels dies explicats. La
    de la base contra la mitjana dels dies d'entrenament només es fa a la passada: el
    fitxer no en desa la predicció.
    """
    from epf.contract.explanation import explained_prediction, summed
    from epf.parameters import HOURS_PER_DAY

    total, magnitude = summed(found["base"], found["values"], 1)
    return [
        (
            total.ravel(),
            magnitude.ravel(),
            explained_prediction(found, HOURS_PER_DAY),
        )
    ]
