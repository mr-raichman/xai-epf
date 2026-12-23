"""What a MAD is divided by to estimate the standard deviation of a normal.

The MAD is the median of the absolute deviations. The constant is the one of
`statsmodels.robust.mad`, which the code of Lago et al. (2021) uses though the article
only says "MAD".
"""

NORMAL_CONSISTENCY = 0.6744897501960817
