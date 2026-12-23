"""The mean absolute error of a forecast."""


def mae(predicted, actual):
    import numpy as np

    return float(np.mean(np.abs(np.asarray(predicted) - np.asarray(actual))))
