"""The network's attribution of the rows explained, DeepExplainer's."""

import collections

# The attribution of each hour's prediction, in EUR/MWh: `base` is `(24,)`, `values`
# `(rows, columns, 24)`, and `inputs` the explained inputs, a column for each one of
# `columns`.
_Explanation = collections.namedtuple("_Explanation", "columns inputs values base")


def explained(X, found):
    """Return the network's attribution of the rows of `X`, in an `_Explanation`.

    `found` is what `network.fit_rows` returns of the attribution: the contributions and
    the base, against the mean prediction of the background rows. As the network does
    not scale what it predicts, the attribution comes out already in EUR/MWh.
    """
    from epf.run.shared.dnn.inputs import inputs

    shown = inputs(X)
    values, base = found
    return _Explanation(list(shown.columns), shown.to_numpy(), values, base)
