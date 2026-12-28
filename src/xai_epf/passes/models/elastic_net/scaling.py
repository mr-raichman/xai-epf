"""The transformation of Lago et al. (2021): the asinh over the median and the MAD.

It stabilizes the variance, and admits a price at zero or below, as the logarithm of
Uniejewski et al. (2016) does not.
"""

from collections.abc import Sequence

import numpy as np

# What the MAD, the median of the absolute deviations, is divided by to estimate the
# standard deviation of a normal: the constant of `statsmodels.robust.mad`, which the
# code of Lago et al. (2021) uses though the article only says "MAD".
NORMAL_CONSISTENCY = 0.6744897501960817


class Scaler:
    """The transformation, with the median and the scale of each column of `values`.

    A column without a MAD is refused by its name of `names`, where the code of Lago et
    al. (2021) divides by zero in silence; with `std_where_flat`, its standard deviation
    is its scale instead. That is a solar forecast at an evening hour, zero on more than
    half of the days and of thousands of MW on the others. A column that does not move
    at all has no scale of either kind.
    """

    def __init__(
        self, values: np.ndarray, names: Sequence[str], *, std_where_flat: bool
    ) -> None:
        from xai_epf import Refusal
        from xai_epf.wording import with_first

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
        return np.arcsinh((values - self.median) / self.scale)

    def back(self, values: np.ndarray) -> np.ndarray:
        return np.sinh(values) * self.scale + self.median
