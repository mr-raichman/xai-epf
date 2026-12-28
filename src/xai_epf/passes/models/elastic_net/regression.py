"""The linear model of each hour, fitted with scikit-learn, and all that reads one.

Each hour has its model, fitted only with the rows of its hour of the hourly matrix,
which carry the forecasts and the schedule at that hour, as Uniejewski et al. (2016)
carry the load forecast there. The penalty is one for the 24 hours, as in the article.
What scales a column comes from the fitting rows, never from the rows predicted.
"""

from typing import NamedTuple

import numpy as np
import pandas as pd

from xai_epf.columns import HOUR
from xai_epf.passes.models.elastic_net.scaling import Scaler
from xai_epf.passes.models.family import Rows


class _Standard(NamedTuple):
    """The mean and the deviation of each column of an hour's matrix."""

    mean: np.ndarray
    deviation: np.ndarray

    def forward(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / self.deviation


class _Design(NamedTuple):
    """How the rows of an hour become the matrix of its model.

    `columns` are those of the matrix in their order, the ones `inputs` transforms and
    then the dummies of the day of the week. `target` transforms what is predicted, and
    returns it to EUR/MWh.
    """

    columns: list[str]
    inputs: Scaler
    standard: _Standard
    target: Scaler

    def matrix(self, rows: pd.DataFrame) -> np.ndarray:
        return self.standard.forward(_transformed(rows, self.columns, self.inputs))


class _PreparedHour(NamedTuple):
    """The rows of an hour as its model is fitted on them, all transformed."""

    design: _Design
    matrix: np.ndarray
    target: np.ndarray


class _Line(NamedTuple):
    """What an elastic net fits on a matrix, a coefficient a column."""

    coefficients: np.ndarray
    intercept: float
    iterations: int

    def at(self, matrix: np.ndarray) -> np.ndarray:
        return matrix @ self.coefficients + self.intercept


class _Hour(NamedTuple):
    """The model of an hour, and what it takes to read it.

    `background` is the mean of each column of its matrix, from which the contributions
    are counted.
    """

    line: _Line
    background: np.ndarray
    design: _Design


# The fitting rows and the models of the 24 hours, in order, which this module alone
# reads.
type Prepared = tuple[_PreparedHour, ...]
type Hours = tuple[_Hour, ...]


class LinearAttribution(NamedTuple):
    """The exact SHAP value of a linear model, in the transformed space.

    The contributions of each row, a column each, the base of its hour, and the row's
    prediction in that space, `transformed`, which base plus contributions return.
    """

    values: pd.DataFrame
    base: pd.Series
    transformed: pd.Series


def _by_hour(X: pd.DataFrame) -> list[np.ndarray]:
    """Return the positions of the rows of each hour."""
    from xai_epf.days import HOURS_PER_DAY

    hours = X[HOUR].to_numpy()
    return [np.flatnonzero(hours == hour) for hour in range(HOURS_PER_DAY)]


def _transformed(rows: pd.DataFrame, columns: list[str], inputs: Scaler) -> np.ndarray:
    """Return the rows as the matrix of an hour, before standardizing."""
    scaled = len(inputs.median)
    values = rows[columns].to_numpy(dtype=float)
    return np.hstack([inputs.forward(values[:, :scaled]), values[:, scaled:]])


def prepared(training: Rows) -> Prepared:
    y = training.y.to_numpy(dtype=float)
    return tuple(
        _prepared_hour(training.X.iloc[rows], y[rows]) for rows in _by_hour(training.X)
    )


def _prepared_hour(rows: pd.DataFrame, target: np.ndarray) -> _PreparedHour:
    from xai_epf.columns import DAY_OF_WEEK_COLUMNS
    from xai_epf.information import PRICE

    # A column that does not move in the hour's rows does not enter: the solar forecast
    # at night.
    moving = [
        column
        for column in rows.columns
        if column != HOUR and rows[column].nunique() > 1
    ]
    scaled = [column for column in moving if column not in DAY_OF_WEEK_COLUMNS]
    dummies = [column for column in moving if column in DAY_OF_WEEK_COLUMNS]
    columns = scaled + dummies
    inputs = Scaler(rows[scaled].to_numpy(dtype=float), scaled, std_where_flat=True)
    output = Scaler(target[:, np.newaxis], [PRICE], std_where_flat=False)
    transformed = _transformed(rows, columns, inputs)
    # Each column, the dummies too, at mean zero and variance one over the fitting rows
    # before the penalty, as `lasso.m` does with those of Uniejewski et al. (2016). The
    # variance divides by n, as NumPy does: the documentation of `lasso.m` does not say
    # by how much.
    standard = _Standard(transformed.mean(axis=0), transformed.std(axis=0))
    return _PreparedHour(
        _Design(columns, inputs, standard, output),
        standard.forward(transformed),
        output.forward(target[:, np.newaxis]).ravel(),
    )


def largest_penalty(hours: Prepared, mixing: float) -> float:
    """Return the smallest penalty leaving all the coefficients of the 24 hours at zero.

    That of each hour is scikit-learn's, the maximum over the columns of `|X'y|` divided
    by the rows and by the mixing, on a matrix and a target centred, because the model
    fits an intercept. To leave the 24 at zero it must be the largest of theirs.
    """
    found = []
    for _, matrix, target in hours:
        product = (matrix - matrix.mean(axis=0)).T @ (target - target.mean())
        found.append(np.abs(product).max() / (len(target) * mixing))
    return max(found)


def fit_rows(hours: Prepared, penalty: float, mixing: float) -> Hours:
    return tuple(
        _Hour(
            _elastic_net(matrix, target, penalty, mixing), matrix.mean(axis=0), design
        )
        for design, matrix, target in hours
    )


def _elastic_net(
    matrix: np.ndarray, target: np.ndarray, penalty: float, mixing: float
) -> _Line:
    """Return the elastic net of `target` on `matrix`, `mixing` its share of L1."""
    from sklearn.linear_model import ElasticNet

    from xai_epf.passes.models.elastic_net.hyperparameters import MAX_ITER

    # `lasso.m` stops when the vector of coefficients changes, in L2 norm, less than
    # 1e-4 in relative terms, and scikit-learn when the duality gap does not pass
    # 1e-4 per y·y: the same number of another quantity, scikit-learn's only
    # criterion.
    model = ElasticNet(alpha=penalty, l1_ratio=mixing, max_iter=MAX_ITER)
    model.fit(matrix, target)
    # scikit-learn counts the iterations of each target, and here there is one.
    iterations = np.ravel(model.n_iter_).item()
    return _Line(model.coef_, model.intercept_, iterations)


def iterations(model: Hours) -> list[int]:
    return [hour.line.iterations for hour in model]


def predict_rows(model: Hours, X: pd.DataFrame) -> pd.Series:
    """Return the prediction of each row in EUR/MWh, by the model of its hour."""
    predicted = np.empty(len(X))
    for (line, _, design), rows in zip(model, _by_hour(X), strict=True):
        if len(rows):
            transformed = line.at(design.matrix(X.iloc[rows]))
            predicted[rows] = design.target.back(transformed[:, np.newaxis]).ravel()
    return pd.Series(predicted, index=X.index)


def attribute_rows(model: Hours, X: pd.DataFrame) -> LinearAttribution:
    """Return the attribution of each row's prediction, by the model of its hour.

    The contribution of a column is its coefficient times the distance to the mean of
    the fitting rows of its hour, and zero where the model of the hour does not carry
    it. None is in EUR/MWh: `sinh` is not linear, and no exact version comes out of it.
    """
    columns = X.columns.drop(HOUR)
    values = np.zeros((len(X), len(columns)))
    base, transformed = np.empty(len(X)), np.empty(len(X))
    for (line, background, design), rows in zip(model, _by_hour(X), strict=True):
        if not len(rows):
            continue
        matrix = design.matrix(X.iloc[rows])
        positions = columns.get_indexer(pd.Index(design.columns))
        values[np.ix_(rows, positions)] = line.coefficients * (matrix - background)
        base[rows] = line.intercept + line.coefficients @ background
        transformed[rows] = line.at(matrix)
    return LinearAttribution(
        pd.DataFrame(values, index=X.index, columns=columns),
        pd.Series(base, index=X.index),
        pd.Series(transformed, index=X.index),
    )
