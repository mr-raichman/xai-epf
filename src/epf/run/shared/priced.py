"""A fitted model's prediction as a price, where its matrices carry a reference."""


def priced(fitted, built, days):
    """Return a fitted model predicting in price, if the matrices have a reference.

    `days` are the test days, each one with its 24 hours in order in the prediction of
    `fitted`, the distance to the reference of its day. The prediction in price is the
    sum, the actual price that of the matrices, `built`, and the fitted model saves the
    reference of each row. Without a reference, it returns `fitted` as it is.
    """
    import numpy as np

    from epf.shared.calendar.hours_per_day import HOURS_PER_DAY

    if built.reference is None:
        return fitted
    reference = np.repeat(built.reference.loc[days].to_numpy(), HOURS_PER_DAY)
    return fitted._replace(
        predicted=reference + np.asarray(fitted.predicted, dtype=np.float64),
        actual=built.actual.loc[days].to_numpy().ravel(),
        arrays=fitted.arrays | {"reference": reference},
    )
