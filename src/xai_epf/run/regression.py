"""The elastic net's linear model of each hour, and all that reads what one holds.

The elastic net is the one of Uniejewski et al. (2016). Beside the fit stand its
prediction, its iterations and its attribution, the exact SHAP value of a linear model,
and under them the two robust scalings of Lago et al. (2021), the median's and the asinh
over it: each column's median and scale come from the fitting rows, never from the rows
predicted.

Each hour has its model, fitted only with the rows of its hour of the hourly matrix,
which carry the forecasts and the schedule at that hour, as the article carries the load
forecast there. Prices and inputs go through the transformation of Lago et al. (2021):
the article's logarithmic one admits no prices at zero or below. Before the penalty each
column is standardized over the fitting rows, as `lasso.m` does with the article's, and
the penalty is one for the 24 hours, as in the article.

All is over given rows, the training ones of a seed.
"""

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import pandas as pd

from xai_epf.run.linear_attribution import LinearAttribution
from xai_epf.shared.calendar.calendar_columns import HOUR
from xai_epf.shared.elastic_net_fit import ElasticNetFit


class _Standard(NamedTuple):
    """The mean and the deviation of each column of the matrix over the fitting rows."""

    mean: np.ndarray
    scale: np.ndarray


class _Hour(NamedTuple):
    """The model of an hour and what it takes to read it.

    `model` is the fitted line, and `background` the mean of each column of its matrix,
    from which the contributions come. `columns` are those of the matrix in their order,
    the scaled ones and then the dummies of the day of the week, without any of those
    that do not move in the hour's rows. `inputs` scales the inputs, `standard`
    standardizes the matrix, and `target` scales the target and is what returns to
    EUR/MWh.
    """

    model: ElasticNetFit
    background: np.ndarray
    columns: list[str]
    inputs: "_Scaler"
    standard: _Standard
    target: "_Scaler"


# The elastic net of a seed: the model of each hour, which this module alone reads.
type Hours = tuple[_Hour, ...]


def _unstandardized(
    rows: pd.DataFrame, columns: list[str], inputs: "_Scaler"
) -> np.ndarray:
    """Return the rows as the matrix of an hour, before standardizing."""
    scaled = len(inputs.median)
    values = rows[columns].to_numpy(dtype=float)
    return np.hstack([inputs.forward(values[:, :scaled]), values[:, scaled:]])


def _design(
    rows: pd.DataFrame, columns: list[str], inputs: "_Scaler", standard: _Standard
) -> np.ndarray:
    """Return the rows as the matrix of an hour's model.

    The inputs, transformed, and the dummies of the day of the week, standardized.
    """
    return (_unstandardized(rows, columns, inputs) - standard.mean) / standard.scale


def _prepared(
    rows: pd.DataFrame, target: pd.Series
) -> tuple[tuple[list[str], "_Scaler", _Standard, "_Scaler"], np.ndarray, np.ndarray]:
    """Prepare the rows of an hour for its model.

    It returns what it takes to read the model, the `columns`, the `inputs`, the
    `standard` and the `target` of `_Hour`, the matrix and the transformed target. A
    column that does not move in the hour's rows does not enter, which is the solar
    forecast at night. One that moves without a MAD is scaled by its standard deviation,
    which is the solar one of summer evenings: the transformation of Lago et al. (2021)
    would refuse it.
    """
    from xai_epf.shared.calendar.calendar_columns import DAY_OF_WEEK_COLUMNS

    moving = [
        column
        for column in rows.columns
        if column != HOUR and rows[column].nunique() > 1
    ]
    scaled = [column for column in moving if column not in DAY_OF_WEEK_COLUMNS]
    dummies = [column for column in moving if column in DAY_OF_WEEK_COLUMNS]
    inputs = _Scaler(rows[scaled].to_numpy(dtype=float), scaled, std_where_flat=True)
    output = _Scaler(
        target.to_numpy(dtype=float)[:, np.newaxis],
        [str(target.name)],
        std_where_flat=False,
    )
    columns = scaled + dummies
    unstandardized = _unstandardized(rows, columns, inputs)
    # Each column, the dummies too, at mean zero and variance one over the fitting rows
    # before the penalty, as `lasso.m` does with those of Uniejewski et al. (2016). The
    # variance divides by n, as NumPy does: the documentation of `lasso.m` does not say
    # by how much.
    standard = _Standard(unstandardized.mean(axis=0), unstandardized.std(axis=0))
    scaled_target = output.forward(target.to_numpy(dtype=float)[:, np.newaxis]).ravel()
    return (
        (columns, inputs, standard, output),
        _design(rows, columns, inputs, standard),
        scaled_target,
    )


def _fit_hour(
    rows: pd.DataFrame, target: pd.Series, penalty: float, mixing: float
) -> _Hour:
    """Fit the model of an hour with its rows and no more."""
    from xai_epf.outside import sklearn
    from xai_epf.run.hyperparameters import MAX_ITER

    prepared, matrix, scaled_target = _prepared(rows, target)
    model = sklearn.elastic_net(matrix, scaled_target, penalty, mixing, MAX_ITER)
    return _Hour(model, matrix.mean(axis=0), *prepared)


def _by_hour(X: pd.DataFrame) -> list[np.ndarray]:
    """Return the positions of the rows of each hour."""
    from xai_epf.shared.calendar.hours_per_day import HOURS_PER_DAY

    hours = X[HOUR].to_numpy()
    return [np.flatnonzero(hours == hour) for hour in range(HOURS_PER_DAY)]


def fit_rows(X: pd.DataFrame, y: pd.Series, penalty: float, mixing: float) -> Hours:
    """Fit the 24 models, each one with the rows of its hour and no other."""
    return tuple(
        _fit_hour(X.iloc[rows], y.iloc[rows], penalty, mixing) for rows in _by_hour(X)
    )


def iterations(model: Hours) -> list[int]:
    """Return the iterations of the coordinate descent of each hour's model."""
    return [fitted.model.iterations for fitted in model]


def largest_penalty(X: pd.DataFrame, y: pd.Series, mixing: float) -> float:
    """Return the smallest penalty leaving all the coefficients of the 24 hours at zero.

    It is with the mixing `mixing`. That of each hour is scikit-learn's, the maximum
    over the columns of `|X'y|` divided by the rows and by the mixing, on the matrix and
    the target of the hour's model centred, because the model fits an intercept. A
    single penalty serves the 24 hours, and to leave them all at zero it must be the
    largest of the 24.
    """
    found = []
    for rows in _by_hour(X):
        _, matrix, target = _prepared(X.iloc[rows], y.iloc[rows])
        product = (matrix - matrix.mean(axis=0)).T @ (target - target.mean())
        found.append(np.abs(product).max() / (len(target) * mixing))
    return max(found)


def _linear(
    matrix: np.ndarray, coefficients: np.ndarray, intercept: float
) -> np.ndarray:
    """Return the prediction of an hour's model of each row of `matrix`.

    The product of the row by the coefficients, plus the intercept, in the transformed
    space.
    """
    return matrix @ coefficients + intercept


def predict_rows(model: Hours, X: pd.DataFrame) -> pd.Series:
    """Return the prediction of each row in EUR/MWh, by the model of its hour."""
    from xai_epf.run.elastic_net_name import NAME

    predicted = np.empty(len(X))
    for fitted, rows in zip(model, _by_hour(X), strict=True):
        if len(rows):
            matrix = _design(
                X.iloc[rows], fitted.columns, fitted.inputs, fitted.standard
            )
            line = fitted.model
            transformed = _linear(matrix, line.coefficients, line.intercept)
            predicted[rows] = fitted.target.back(transformed[:, np.newaxis]).ravel()
    return pd.Series(predicted, index=X.index, name=NAME)


class _Median:
    """The value centred on the median of each column and divided by its MAD.

    A column without a MAD is refused, where the article's code divides by zero without
    saying anything. Whoever declares `std_where_flat` puts the standard deviation there
    instead: it is the case of a solar forecast that is zero more than half of the days
    at an evening hour and that the other half reaches thousands of MW. A column that
    does not move at all has no scale of any kind, and whoever wants to fit it must take
    it out before. `names` are the names of the columns, which say which one is refused.
    """

    def __init__(
        self, values: np.ndarray, names: Sequence[str], *, std_where_flat: bool
    ) -> None:
        from xai_epf import Refusal
        from xai_epf.run.normal_consistency import NORMAL_CONSISTENCY
        from xai_epf.shared.counted import with_first

        self.median = np.median(values, axis=0)
        scale = np.median(np.abs(values - self.median), axis=0) / NORMAL_CONSISTENCY
        if std_where_flat:
            scale = np.where(scale > 0, scale, np.std(values, axis=0))
        flat = [name for name, spread in zip(names, scale, strict=True) if not spread]
        if flat:
            raise Refusal(
                with_first(
                    len(flat),
                    "column has no dispersion in the fitting rows",
                    "columns have no dispersion in the fitting rows",
                    flat[0],
                )
            )
        self.scale = scale

    def forward(self, values: np.ndarray) -> np.ndarray:
        return (values - self.median) / self.scale

    def back(self, values: np.ndarray) -> np.ndarray:
        return values * self.scale + self.median


class _Scaler(_Median):
    """The variance-stabilizing transformation: the asinh of the value of `_Median`."""

    def forward(self, values: np.ndarray) -> np.ndarray:
        return np.arcsinh(super().forward(values))

    def back(self, values: np.ndarray) -> np.ndarray:
        return super().back(np.sinh(values))


def attribute_rows(model: Hours, X: pd.DataFrame) -> LinearAttribution:
    """Return each row's attribution: the contributions, the base and the prediction.

    The contribution of a column is its coefficient times the distance to the mean of
    the fitting rows of its hour. They are in the transformed space of Lago et al.
    (2021) and not in EUR/MWh: `sinh` is not linear and no exact version comes out of
    it. A column the model of an hour does not carry has zero there.
    """
    columns = X.columns.drop(HOUR)
    values = np.zeros((len(X), len(columns)))
    base, transformed = np.empty(len(X)), np.empty(len(X))
    for fitted, rows in zip(model, _by_hour(X), strict=True):
        if not len(rows):
            continue
        matrix = _design(X.iloc[rows], fitted.columns, fitted.inputs, fitted.standard)
        coefficients, intercept = fitted.model.coefficients, fitted.model.intercept
        positions = columns.get_indexer(pd.Index(fitted.columns))
        values[np.ix_(rows, positions)] = coefficients * (matrix - fitted.background)
        base[rows] = intercept + coefficients @ fitted.background
        transformed[rows] = _linear(matrix, coefficients, intercept)
    return LinearAttribution(
        pd.DataFrame(values, index=X.index, columns=columns),
        pd.Series(base, index=X.index),
        pd.Series(transformed, index=X.index),
    )
