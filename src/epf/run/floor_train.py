"""The floor of the merit order of Trebbien et al. (2023), and its pass.

A cubic polynomial of the forecast residual load at the hour. It is scored and not
explained.
"""

# Name of the model and of its family.
_NAME = "floor"

# Degree of the polynomial, the cubic of Trebbien et al. (2023).
_FLOOR_DEGREE = 3

# The columns it reads from the hourly matrix, without which it is not fitted.
_READS = ("demand_fcst", "wind_fcst", "solar_fcst")

# The family, as a pass plans it: the degree, no search, and what it reads.
FAMILIES = {
    _NAME: {
        "fixed": {"degree": _FLOOR_DEGREE},
        "kept": 0,
        "searched_as": _NAME,
        "ljung_box_tested": True,
        "interpreted": False,
        "benchmark": True,
        "reads": _READS,
    }
}


def _fitted(X, y, parts):
    """Fit the cubic with the training rows and predict the test ones from it.

    It also returns the coefficients and the training rows, to draw the cubic from them.
    """
    import numpy as np

    from epf.run.shared.fitted_model import Fitted

    training, test = X.index.isin(parts.training), X.index.isin(parts.test)
    demand, wind, solar = _READS
    load = (X[demand] - X[wind] - X[solar]).to_numpy()
    coefficients = np.polyfit(load[training], y[training].to_numpy(), _FLOOR_DEGREE)
    return Fitted(
        np.polyval(coefficients, load[test]),
        y[test].to_numpy(),
        {
            "coefficients": coefficients,
            "load_training": load[training],
            "actual_training": y[training].to_numpy(),
        },
    )


def train(family, folder, seed, configuration, explained_days, built):
    """Fit, score and save a configuration of a seed's plan.

    `explained_days` does nothing there, because the family explains nothing, and
    `built` are the pass's matrices.
    """
    import pandas as pd

    from epf.run.shared import partition
    from epf.run.shared.record import save_model
    from epf.shared.family_folders import family_files

    X, _ = built.hourly
    # The price of each row, which the floor predicts also where the other families
    # predict the distance to the reference.
    y = pd.Series(built.actual.to_numpy().ravel(), index=X.index)
    parts = partition.partition(built, seed)
    rank = configuration["rank"]
    fitted = _fitted(X, y, parts)
    path = folder / family_files.MODEL.format(seed=seed, rank=rank)
    save_model(path, parts, None, fitted, rank)
