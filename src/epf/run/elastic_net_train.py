"""La passada de l'elastic net d'Uniejewski et al. (2016)."""


def _fitted(X, y, parts, explained, numbers, information_set):
    """Ajusta els 24 models d'una configuració i n'explica les files explicades.

    El càstig i la barreja són els de `numbers`, i els grups de les columnes, els de
    l'information set resolt `information_set`.
    """
    import numpy as np

    from epf.shared.units import TRANSFORMED_UNITS
    from epf.run.shared.additivity.additivity_tolerance import TRANSFORMED_TOLERANCE
    from epf.shared.groups.column_group import group
    from epf.run import regression
    from epf.run.shared.fitted_model import Fitted

    training, test, shown = (
        X.index.isin(days) for days in (parts.training, parts.test, explained)
    )
    model = regression.fit_rows(
        X[training], y[training], numbers["penalty"], numbers["mixing"]
    )
    explanation = regression.attribute_rows(model, X[shown])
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
        stored=_sums,
    )


def train(family, folder, seed, configuration, explained_days, built):
    """Ajusta, comprova, puntua i desa una configuració del pla d'una seed.

    `explained_days` són els dies de prova que s'expliquen, tots amb `None`, i `built`
    les matrius de la passada. Torna com s'ha aturat l'ajust, en una línia.
    """
    from epf.shared.family_folders import family_files
    from epf.run.shared import partition
    from epf.run.shared.record import save_model
    from epf.run.shared.priced import priced
    from epf.run.shared.stop_reasons import STOPPED

    X, y = built.hourly
    parts = partition.partition(built, seed)
    explained = parts.test if explained_days is None else parts.test[:explained_days]
    rank = configuration["rank"]
    fitted = priced(
        _fitted(X, y, parts, explained, configuration["numbers"], built.information),
        built,
        parts.test,
    )
    path = folder / family_files.MODEL.format(seed=seed, rank=rank)
    save_model(path, parts, explained, fitted, rank)
    why, most = _stopped(fitted.arrays["iterations"])
    counted = "1 iteració" if most == 1 else f"{most} iteracions"
    return f"com a molt {counted} en una hora; {STOPPED[why]}"


def _sums(found):
    """Torna la suma de l'elastic net sobre el seu fitxer, a l'espai transformat."""
    from epf.run.shared.additivity.explanation_sum import summed

    return [(*summed(found["base"], found["values"], 1), found["transformed"])]


def _stopped(iterations):
    """Torna per què s'aturen els models de les hores, i les iteracions del més llarg.

    `iterations` són les de cada hora. Per `"ceiling"`, `MAX_ITER`, si alguna hi arriba,
    i si no per `"tolerance"`, la del descens de coordenades.
    """
    from epf.run.hyperparameters import MAX_ITER

    most = max(iterations)
    return ("ceiling" if most >= MAX_ITER else "tolerance"), most
