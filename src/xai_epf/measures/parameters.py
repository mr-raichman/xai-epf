"""The values chosen for the measures: lags, equivalence, top groups and the like."""

from xai_epf.inputs.days import DAYS_PER_WEEK

# Lags of the Ljung-Box test, twice the weekly period, as Hyndman and Athanasopoulos
# (2021) advise for a seasonal series.
LAGS = 2 * DAYS_PER_WEEK

# Half the region of equivalence of the Bayesian t, as a share of the mean MAE of the
# pair over the seeds: the 1 % that Benavoli et al. (2017) take for accuracy.
ROPE = 0.01

# The top groups that two agreements of Krishna et al. (2024) compare.
TOP = 3

# The strongest partners of each series in the interactions, the "three of the most
# important interacting features" of Trebbien (2023b).
PARTNERS = 3

# The hours 22 to 24 of the day before's price, 21 to 23 counted from 0: the evening
# that Uniejewski et al. (2016) find chosen more than the hour itself.
LATE_HOURS = [21, 22, 23]
