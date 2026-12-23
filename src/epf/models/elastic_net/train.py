"""La passada de l'elastic net d'Uniejewski et al. (2016)."""

from epf.models.elastic_net import regression
from epf.models.elastic_net.hyperparameters import NAME
from epf.models.elastic_net.scaling import NORMAL_CONSISTENCY
from epf.models.hyperparameters import MAX_ITER
from epf.parameters import THREADS

# La família, com la planifica una passada: tots els números fixos que llegeixen els
# seus trials i els seus ajustos, i les `BEST` millors diferents de cada seed de la seva
# pròpia cerca.
FAMILIES = {
    NAME: {
        "fixed": {
            "max_iter": MAX_ITER,
            "normal_consistency": NORMAL_CONSISTENCY,
            "threads": THREADS,
        },
        "kept": "BEST",
        "searched_as": NAME,
        "ljung_box_tested": True,
        "interpreted": True,
        "benchmark": False,
        "selection": True,
    }
}


def _fitted(X, y, parts, explained, numbers, information_set):
    """Ajusta els 24 models d'una configuració i n'explica les files explicades.

    El càstig i la barreja són els de `numbers`, i els grups de les columnes, els de
    l'information set resolt `information_set`.
    """
    import numpy as np

    from epf.contract.explanation import TRANSFORMED_TOLERANCE, TRANSFORMED_UNITS, group
    from epf.contract.record import Fitted
    from epf.models.elastic_net import attribution

    training, test, shown = (
        X.index.isin(days) for days in (parts.training, parts.test, explained)
    )
    model = regression.fit_rows(
        X[training], y[training], numbers["penalty"], numbers["mixing"]
    )
    explanation = attribution.attribute_rows(model, X[shown])
    gap = np.abs(
        explanation.base + explanation.values.sum(axis=1) - explanation.transformed
    ).max()
    return Fitted(
        regression.predict_rows(model, X[test]).to_numpy(),
        y[test].to_numpy(),
        {
            "columns": np.array(explanation.values.columns, dtype=str),
            "groups": np.array(
                [
                    group(column, information_set)
                    for column in explanation.values.columns
                ]
            ),
            "inputs": X.loc[shown, explanation.values.columns].to_numpy(),
            "unit": TRANSFORMED_UNITS,
            "values": explanation.values.to_numpy(),
            "base": explanation.base.to_numpy(),
            "transformed": explanation.transformed.to_numpy(),
            "iterations": np.array(regression.iterations(model)),
        },
        gap,
        TRANSFORMED_TOLERANCE,
        stored=attribution.sums,
    )


def train(family, folder, seed, configuration, explained_days, built):
    """Ajusta, comprova, puntua i desa una configuració del pla d'una seed.

    `explained_days` són els dies de prova que s'expliquen, tots amb `None`, i `built`
    les matrius de la passada. Torna com s'ha aturat l'ajust, en una línia.
    """
    from epf import paths
    from epf.contract import matrix
    from epf.contract.record import STOPPED, priced, save_model

    X, y = built.hourly
    parts = matrix.partition(built, seed)
    explained = parts.test if explained_days is None else parts.test[:explained_days]
    rank = configuration["rank"]
    fitted = priced(
        _fitted(X, y, parts, explained, configuration["numbers"], built.information),
        built,
        parts.test,
    )
    path = folder / paths.MODEL.format(seed=seed, rank=rank)
    save_model(path, parts, explained, fitted, rank)
    why, most = regression.stopped(fitted.arrays["iterations"])
    counted = "1 iteració" if most == 1 else f"{most} iteracions"
    return f"com a molt {counted} en una hora; {STOPPED[why]}"
