"""The elastic net's linear model of each hour, and all that reads what one holds.

The elastic net is the one of Uniejewski et al. (2016). Beside the fit stand its
prediction, its iterations and its attribution, the exact SHAP value of a linear model,
and under them the two robust scalings of Lago et al. (2021), the median's and the asinh
over it: each column's median and scale come from the fitting rows, never from the rows
predicted.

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
import pandas as pd

from epf.shared.calendar.calendar_columns import HOUR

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

# L'atribució de cada fila, a l'espai transformat: les contribucions per columna, la
# base de l'hora de la fila i la predicció de la fila al mateix espai, que és la que
# base més contribucions ha de tornar.
_Explanation = collections.namedtuple("_Explanation", "values base transformed")


def _unstandardized(rows, fitted):
    """Torna les files com la matriu d'una hora, `fitted`, abans d'estandarditzar."""
    scaled = len(fitted.inputs.median)
    values = rows[fitted.columns].to_numpy(dtype=float)
    return np.hstack([fitted.inputs.forward(values[:, :scaled]), values[:, scaled:]])


def _design(rows, fitted):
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
    from epf.shared.calendar.calendar_columns import DAY_OF_WEEK_COLUMNS

    moving = [
        column
        for column in rows.columns
        if column != HOUR and rows[column].nunique() > 1
    ]
    scaled = [column for column in moving if column not in DAY_OF_WEEK_COLUMNS]
    dummies = [column for column in moving if column in DAY_OF_WEEK_COLUMNS]
    inputs = _Scaler(rows[scaled].to_numpy(dtype=float), scaled, std_where_flat=True)
    output = _Scaler(target.to_numpy(dtype=float)[:, np.newaxis], [target.name])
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
    return fitted, _design(rows, fitted), scaled_target


def _fit_hour(rows, target, penalty, mixing):
    """Ajusta el model d'una hora amb les seves files i prou."""
    from epf.run.hyperparameters import MAX_ITER

    fitted, matrix, scaled_target = _prepared(rows, target)
    from epf.outside import sklearn

    model = sklearn.elastic_net(matrix, scaled_target, penalty, mixing, MAX_ITER)
    return fitted._replace(model=model, background=matrix.mean(axis=0))


def _by_hour(X):
    """Torna les posicions de les files de cada hora."""
    from epf.shared.calendar.hours_per_day import HOURS_PER_DAY

    hours = X[HOUR].to_numpy()
    return [np.flatnonzero(hours == hour) for hour in range(HOURS_PER_DAY)]


def fit_rows(X, y, penalty, mixing):
    """Ajusta els 24 models, cada un amb les files de la seva hora i cap més."""
    return tuple(
        _fit_hour(X.iloc[rows], y.iloc[rows], penalty, mixing) for rows in _by_hour(X)
    )


def iterations(model):
    """Torna les iteracions del descens de coordenades del model de cada hora."""
    return [fitted.model.iterations for fitted in model]


def largest_penalty(X, y, mixing):
    """Torna el càstig més petit que deixa a zero tots els coeficients de les 24 hores.

    És amb la barreja `mixing`. El de cada hora és el de scikit-learn, el màxim sobre
    les columnes de `|X'y|` dividit per les files i per la barreja, sobre la matriu i
    l'objectiu del model de l'hora centrats, perquè el model ajusta un terme constant.
    Un sol càstig serveix les 24 hores, i per deixar-les totes a zero ha de ser el més
    gran dels 24.
    """
    found = []
    for rows in _by_hour(X):
        _, matrix, target = _prepared(X.iloc[rows], y.iloc[rows])
        product = (matrix - matrix.mean(axis=0)).T @ (target - target.mean())
        found.append(np.abs(product).max() / (len(target) * mixing))
    return max(found)


def _linear(model, matrix):
    """Torna la predicció del model d'una hora, `model`, de cada fila de `matrix`.

    El producte de la fila pels coeficients, més el terme constant, a l'espai
    transformat.
    """
    return matrix @ model.coefficients + model.intercept


def predict_rows(model, X):
    """Torna la predicció de cada fila en EUR/MWh, del model de la seva hora."""
    from epf.run.elastic_net_name import NAME

    predicted = np.empty(len(X))
    for fitted, rows in zip(model, _by_hour(X), strict=True):
        if len(rows):
            transformed = _linear(fitted.model, _design(X.iloc[rows], fitted))
            predicted[rows] = fitted.target.back(transformed[:, np.newaxis]).ravel()
    return pd.Series(predicted, index=X.index, name=NAME)


class _Median:
    """El valor centrat en la mediana de cada columna i dividit per la seva MAD.

    Una columna sense MAD es refusa, on el codi de l'article divideix per zero sense dir
    res. Qui declara `std_where_flat` hi posa en canvi la desviació típica: és el cas
    d'una previsió solar que val zero més de la meitat dels dies a una hora del vespre i
    que l'altra meitat arriba a milers de MW. Una columna que no es mou gens no té
    escala de cap mena, i qui la vulgui ajustar l'ha de treure abans. `names` són els
    noms de les columnes, que diuen quina es refusa.
    """

    def __init__(self, values, names, std_where_flat=False):
        from epf import Refusal
        from epf.run.normal_consistency import NORMAL_CONSISTENCY

        self.median = np.median(values, axis=0)
        scale = np.median(np.abs(values - self.median), axis=0) / NORMAL_CONSISTENCY
        if std_where_flat:
            scale = np.where(scale > 0, scale, np.std(values, axis=0))
        flat = [name for name, spread in zip(names, scale, strict=True) if not spread]
        if len(flat) == 1:
            raise Refusal(f"1 columna no té dispersió a les files d'ajust, {flat[0]}")
        if flat:
            raise Refusal(
                f"{len(flat)} columnes no tenen dispersió a les files d'ajust, la "
                f"primera {flat[0]}"
            )
        self.scale = scale

    def forward(self, values):
        return (values - self.median) / self.scale

    def back(self, values):
        return values * self.scale + self.median


class _Scaler(_Median):
    """La transformació que estabilitza la variància: l'asinh del valor de `_Median`."""

    def forward(self, values):
        return np.arcsinh(super().forward(values))

    def back(self, values):
        return super().back(np.sinh(values))


def attribute_rows(model, X):
    """Torna l'atribució de cada fila: les contribucions, la base i la predicció.

    La contribució d'una columna és el seu coeficient per la distància a la mitjana de
    les files d'ajust de la seva hora. Són a l'espai transformat de Lago et al. (2021) i
    no en EUR/MWh: `sinh` no és lineal i no en surt cap versió exacta. Una columna que
    el model d'una hora no porta hi té zero.
    """
    columns = [column for column in X.columns if column != HOUR]
    values = np.zeros((len(X), len(columns)))
    base, transformed = np.empty(len(X)), np.empty(len(X))
    for fitted, rows in zip(model, _by_hour(X), strict=True):
        if not len(rows):
            continue
        matrix = _design(X.iloc[rows], fitted)
        coefficients = fitted.model.coefficients
        positions = [columns.index(column) for column in fitted.columns]
        values[np.ix_(rows, positions)] = coefficients * (matrix - fitted.background)
        base[rows] = fitted.model.intercept + coefficients @ fitted.background
        transformed[rows] = _linear(fitted.model, matrix)
    return _Explanation(
        pd.DataFrame(values, index=X.index, columns=columns),
        pd.Series(base, index=X.index),
        pd.Series(transformed, index=X.index),
    )
