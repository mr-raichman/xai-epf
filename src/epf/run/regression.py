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

import collections
from collections.abc import Sequence

import numpy as np
import pandas as pd

from epf.shared.calendar.calendar_columns import HOUR

# The model of an hour and what it takes to read it. `model` are the coefficients, the
# intercept and the iterations of the fitted line, `sklearn.Fit`, and `columns` those of
# the model's matrix in their order, the scaled ones and then the dummies of the day of
# the week, without any of those that do not move in the hour's rows. `inputs` scales
# the inputs, `standard` standardizes the matrix, `target` scales the target and is what
# returns to EUR/MWh, and `background` is the mean of each column of the matrix, from
# which the contributions come.
_Hour = collections.namedtuple(
    "_Hour", "model columns inputs standard target background"
)

# The mean and the standard deviation of each column of the matrix over the fitting
# rows.
_Standard = collections.namedtuple("_Standard", "mean scale")

# The attribution of each row, in the transformed space: the contributions per column,
# the base of the row's hour and the row's prediction in the same space, which is the
# one base plus contributions must return.
_Explanation = collections.namedtuple("_Explanation", "values base transformed")


def _unstandardized(rows, fitted):
    """Return the rows as the matrix of an hour, `fitted`, before standardizing."""
    scaled = len(fitted.inputs.median)
    values = rows[fitted.columns].to_numpy(dtype=float)
    return np.hstack([fitted.inputs.forward(values[:, :scaled]), values[:, scaled:]])


def _design(rows, fitted):
    """Return the rows as the matrix of an hour's model, `fitted`.

    The inputs, transformed, and the dummies of the day of the week, standardized.
    """
    return (
        _unstandardized(rows, fitted) - fitted.standard.mean
    ) / fitted.standard.scale


def _prepared(rows, target):
    """Prepare the rows of an hour for its model.

    It returns what it takes to read the model, still without a model, the matrix and
    the transformed target. A column that does not move in the hour's rows does not
    enter, which is the solar forecast at night. One that moves without a MAD is scaled
    by its standard deviation, which is the solar one of summer evenings: the
    transformation of Lago et al. (2021) would refuse it.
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
    output = _Scaler(
        target.to_numpy(dtype=float)[:, np.newaxis], [target.name], std_where_flat=False
    )
    fitted = _Hour(None, scaled + dummies, inputs, None, output, None)
    unstandardized = _unstandardized(rows, fitted)
    # Each column, the dummies too, at mean zero and variance one over the fitting rows
    # before the penalty, as `lasso.m` does with those of Uniejewski et al. (2016). The
    # variance divides by n, as NumPy does: the documentation of `lasso.m` does not say
    # by how much.
    fitted = fitted._replace(
        standard=_Standard(unstandardized.mean(axis=0), unstandardized.std(axis=0))
    )
    scaled_target = output.forward(target.to_numpy(dtype=float)[:, np.newaxis]).ravel()
    return fitted, _design(rows, fitted), scaled_target


def _fit_hour(rows, target, penalty, mixing):
    """Fit the model of an hour with its rows and no more."""
    from epf.run.hyperparameters import MAX_ITER

    fitted, matrix, scaled_target = _prepared(rows, target)
    from epf.outside import sklearn

    model = sklearn.elastic_net(matrix, scaled_target, penalty, mixing, MAX_ITER)
    return fitted._replace(model=model, background=matrix.mean(axis=0))


def _by_hour(X):
    """Return the positions of the rows of each hour."""
    from epf.shared.calendar.hours_per_day import HOURS_PER_DAY

    hours = X[HOUR].to_numpy()
    return [np.flatnonzero(hours == hour) for hour in range(HOURS_PER_DAY)]


def fit_rows(X, y, penalty, mixing):
    """Fit the 24 models, each one with the rows of its hour and no other."""
    return tuple(
        _fit_hour(X.iloc[rows], y.iloc[rows], penalty, mixing) for rows in _by_hour(X)
    )


def iterations(model):
    """Return the iterations of the coordinate descent of each hour's model."""
    return [fitted.model.iterations for fitted in model]


def largest_penalty(X, y, mixing):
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


def _linear(model, matrix):
    """Return the prediction of an hour's model, `model`, of each row of `matrix`.

    The product of the row by the coefficients, plus the intercept, in the transformed
    space.
    """
    return matrix @ model.coefficients + model.intercept


def predict_rows(model, X):
    """Return the prediction of each row in EUR/MWh, by the model of its hour."""
    from epf.run.elastic_net_name import NAME

    predicted = np.empty(len(X))
    for fitted, rows in zip(model, _by_hour(X), strict=True):
        if len(rows):
            transformed = _linear(fitted.model, _design(X.iloc[rows], fitted))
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
        from epf import Refusal
        from epf.run.normal_consistency import NORMAL_CONSISTENCY
        from epf.shared.counted import with_first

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

    def forward(self, values):
        return (values - self.median) / self.scale

    def back(self, values):
        return values * self.scale + self.median


class _Scaler(_Median):
    """The variance-stabilizing transformation: the asinh of the value of `_Median`."""

    def forward(self, values):
        return np.arcsinh(super().forward(values))

    def back(self, values):
        return super().back(np.sinh(values))


def attribute_rows(model, X):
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
        matrix = _design(X.iloc[rows], fitted)
        coefficients = fitted.model.coefficients
        positions = columns.get_indexer(fitted.columns)
        values[np.ix_(rows, positions)] = coefficients * (matrix - fitted.background)
        base[rows] = fitted.model.intercept + coefficients @ fitted.background
        transformed[rows] = _linear(fitted.model, matrix)
    return _Explanation(
        pd.DataFrame(values, index=X.index, columns=columns),
        pd.Series(base, index=X.index),
        pd.Series(transformed, index=X.index),
    )
