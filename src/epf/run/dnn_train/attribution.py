"""The network's attribution of the rows explained, DeepExplainer's."""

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
    from epf.run.shared.dnn.inputs import inputs

    shown = inputs(X)
    values, base = found
    return _Explanation(list(shown.columns), shown.to_numpy(), values, base)
