"""Els models de l'elastic net d'Uniejewski et al. (2016): un model lineal per hora.

Cada hora té el seu model, ajustat només amb les files de la seva hora de la matriu per
hora, que porten les previsions i el programa a aquella hora, com l'article hi porta la
previsió de càrrega. Preus i entrades passen per la transformació de Lago et al. (2021):
la logarítmica de l'article no admet preus a zero o per sota. Abans del càstig cada
columna s'estandarditza sobre les files d'ajust, com fa `lasso.m` amb les de l'article,
i el càstig és un per a les 24 hores, com a l'article.

Tot és sobre files donades, les d'entrenament d'una seed.
"""

import collections

import numpy as np

from epf.contract.matrix import HOUR
from epf.models.elastic_net.hyperparameters import MAX_ITER

# El model d'una hora i el que cal per llegir-lo. `model` són els coeficients, el terme
# constant i les iteracions de la recta ajustada, `sklearn.Fit`, i `columns` les de la
# matriu del model en el seu ordre, les escalades i després les dummies del dia de la setmana,
# sense cap de les que no es mouen a les files de l'hora. `inputs` escala les entrades,
# `standard` estandarditza la matriu, `target` escala l'objectiu i és qui torna a
# EUR/MWh, i `background` és la mitjana de cada columna de la matriu, d'on surten les
# contribucions.
_Hour = collections.namedtuple(
    "_Hour", "model columns inputs standard target background"
)

# La mitjana i la desviació típica de cada columna de la matriu sobre les files d'ajust.
_Standard = collections.namedtuple("_Standard", "mean scale")


def _unstandardized(rows, fitted):
    """Torna les files com la matriu d'una hora, `fitted`, abans d'estandarditzar."""
    scaled = len(fitted.inputs.median)
    values = rows[fitted.columns].to_numpy(dtype=float)
    return np.hstack([fitted.inputs.forward(values[:, :scaled]), values[:, scaled:]])


def design(rows, fitted):
    """Torna les files com la matriu del model d'una hora, `fitted`.

    Les entrades, transformades, i les dummies del dia de la setmana, estandarditzades.
    """
    return (
        _unstandardized(rows, fitted) - fitted.standard.mean
    ) / fitted.standard.scale


def _prepared(rows, target):
    """Prepara les files d'una hora per al seu model.

    Torna el que cal per llegir el model, encara sense model, la matriu i l'objectiu
    transformat. Una columna que no es mou a les files de l'hora no hi entra, que és la
    previsió solar de nit. La que es mou sense MAD s'escala per la seva desviació
    típica, que és la solar dels vespres d'estiu: la transformació de Lago et al. (2021)
    la refusaria.
    """
    from epf.contract.matrix import DAY_OF_WEEK_COLUMNS
    from epf.models.elastic_net.scaling import Scaler

    moving = [
        column
        for column in rows.columns
        if column != HOUR and rows[column].nunique() > 1
    ]
    scaled = [column for column in moving if column not in DAY_OF_WEEK_COLUMNS]
    dummies = [column for column in moving if column in DAY_OF_WEEK_COLUMNS]
    inputs = Scaler(rows[scaled].to_numpy(dtype=float), scaled, std_where_flat=True)
    output = Scaler(target.to_numpy(dtype=float)[:, np.newaxis], [target.name])
    fitted = _Hour(None, scaled + dummies, inputs, None, output, None)
    unstandardized = _unstandardized(rows, fitted)
    # Cada columna, les dummies també, a mitjana zero i variància u sobre les files
    # d'ajust abans del càstig, com fa `lasso.m` amb les d'Uniejewski et al. (2016).
    # La variància divideix per n, com NumPy: la documentació de `lasso.m` no diu per
    # quant.
    fitted = fitted._replace(
        standard=_Standard(unstandardized.mean(axis=0), unstandardized.std(axis=0))
    )
    scaled_target = output.forward(target.to_numpy(dtype=float)[:, np.newaxis]).ravel()
    return fitted, design(rows, fitted), scaled_target


def _fit_hour(rows, target, penalty, mixing):
    """Ajusta el model d'una hora amb les seves files i prou."""
    fitted, matrix, scaled_target = _prepared(rows, target)
    from epf.outside import sklearn

    model = sklearn.elastic_net(matrix, scaled_target, penalty, mixing, MAX_ITER)
    return fitted._replace(model=model, background=matrix.mean(axis=0))


def by_hour(X):
    """Torna les posicions de les files de cada hora."""
    from epf.parameters import HOURS_PER_DAY

    hours = X[HOUR].to_numpy()
    return [np.flatnonzero(hours == hour) for hour in range(HOURS_PER_DAY)]


def fit_rows(X, y, penalty, mixing):
    """Ajusta els 24 models, cada un amb les files de la seva hora i cap més."""
    return tuple(
        _fit_hour(X.iloc[rows], y.iloc[rows], penalty, mixing) for rows in by_hour(X)
    )


def iterations(model):
    """Torna les iteracions del descens de coordenades del model de cada hora."""
    return [fitted.model.iterations for fitted in model]


def stopped(iterations):
    """Torna per què s'aturen els models de les hores, i les iteracions del més llarg.

    `iterations` són les de cada hora. Per `"ceiling"`, `MAX_ITER`, si alguna hi arriba,
    i si no per `"tolerance"`, la del descens de coordenades.
    """
    most = max(iterations)
    return ("ceiling" if most >= MAX_ITER else "tolerance"), most


def largest_penalty(X, y, mixing):
    """Torna el càstig més petit que deixa a zero tots els coeficients de les 24 hores.

    És amb la barreja `mixing`. El de cada hora és el de scikit-learn, el màxim sobre
    les columnes de `|X'y|` dividit per les files i per la barreja, sobre la matriu i
    l'objectiu del model de l'hora centrats, perquè el model ajusta un terme constant.
    Un sol càstig serveix les 24 hores, i per deixar-les totes a zero ha de ser el més
    gran dels 24.
    """
    found = []
    for rows in by_hour(X):
        _, matrix, target = _prepared(X.iloc[rows], y.iloc[rows])
        product = (matrix - matrix.mean(axis=0)).T @ (target - target.mean())
        found.append(np.abs(product).max() / (len(target) * mixing))
    return max(found)


def linear(model, matrix):
    """Torna la predicció del model d'una hora, `model`, de cada fila de `matrix`.

    El producte de la fila pels coeficients, més el terme constant, a l'espai
    transformat.
    """
    return matrix @ model.coefficients + model.intercept


def predict_rows(model, X):
    """Torna la predicció de cada fila en EUR/MWh, del model de la seva hora."""
    import pandas as pd

    from epf.models.elastic_net.hyperparameters import NAME

    predicted = np.empty(len(X))
    for fitted, rows in zip(model, by_hour(X), strict=True):
        if len(rows):
            transformed = linear(fitted.model, design(X.iloc[rows], fitted))
            predicted[rows] = fitted.target.back(transformed[:, np.newaxis]).ravel()
    return pd.Series(predicted, index=X.index, name=NAME)
