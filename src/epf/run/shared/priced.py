"""A fitted model's prediction as a price, where its matrices carry a reference."""


def priced(fitted, built, days):
    """Torna un model ajustat amb la predicció en preu, si les matrius tenen referència.

    `days` són els dies de prova, cada un amb les seves 24 hores en ordre a la predicció
    de `fitted`, la distància a la referència del seu dia. La predicció en preu és la
    suma, el preu real el de les matrius, `built`, i el model ajustat desa la referència
    de cada fila. Sense referència, torna `fitted` tal qual.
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
