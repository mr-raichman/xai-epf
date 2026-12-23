"""How near a forecast is to the price: its MAE, its MSE and its R².

An error is the actual price less the forecast.
"""

import numpy as np


def mae(error):
    """Return the mean absolute error of all the errors together."""
    return float(np.mean(np.abs(error)))


def mse(error):
    """Return the mean squared error of all the errors together."""
    return float(np.mean(error**2))


def squares(values):
    """Return the sum of the squares of some values about their mean."""
    return np.sum((values - np.mean(values)) ** 2)


def r2(error, actual):
    """Return the R² of all the errors together, over the mean of the price `actual`."""
    return float(1 - np.sum(error**2) / squares(actual))
