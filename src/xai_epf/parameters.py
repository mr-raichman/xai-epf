"""The values chosen for the whole project, and the lean variants that replace some.

They are a measurement's, and a lean pass changes those of its variant. Each name in
capitals is found by that alone, and saved with every pass by that name.
"""

import datetime as dt

### Period and partition ###

# The period that is described, from the first day of the D+1 forecasts to the last
# Monday of the downloaded data, in weeks from Tuesday to Monday. Every choice is made
# within it.
DEVELOPMENT = (dt.date(2019, 1, 1), dt.date(2026, 9, 28))

# Percentages of the weeks that go to training, to validation and to test, those of
# Trebbien et al. (2023).
SHARES = (48, 32, 20)

# One partition per seed: twice the ten of Trebbien et al. (2023), so that their test
# weeks cover nearly the whole period.
SEEDS = tuple(range(20))


### Fit and search ###

# The seed that every random choice of the project comes from.
PROJECT_SEED = 0

# Trials of the search of each family at each seed: with `None`, its own, the whole grid
# of the tree and of the elastic net and 100 of the network; a number, that of a lean
# pass, limits them all.
TRIALS: int | None = None

# The best different configurations of each seed that are explained: Trebbien et al.
# (2023) keep the ten best.
BEST = 10


### Explanation ###

# Test days of each seed that are explained, counted from the first. `None` means all
# of them, the whole protocol.
EXPLAINED_DAYS: int | None = None

# Explained rows of each seed over which the interactions of the tree are computed,
# chosen at random with the seed: with 2000, the three strongest partners of each series
# are those of all the rows in 96.4 % of the samples or more, in one seed.
INTERACTION_ROWS = 2000


### Processes ###

# How many processes do the trials and the fits of a pass at once.
WORKERS = 4

# The threads of each process, always the same: with others a fit gives other
# numbers, and with these a pass gives the same ones however many the processes are.
THREADS = 4


### Lean variants ###

# What a lean pass puts in place of the measurement's values, and nothing more, in
# variants: each dictionary named `LEAN`, or `LEAN_` and a number, is one, chosen by
# that number. The seeds of each are among those that make the neural network's first
# trials cheap, as long as they do not change its space or the sampler's seed, and the
# three sets share none, because a pass extends any lean study it finds.

# The fastest, to compare two passes byte by byte and see that the code does not fail:
# two seeds of two configurations, the least that makes each number between seeds and
# within one.
LEAN = {"SEEDS": (3, 11), "TRIALS": 2, "EXPLAINED_DAYS": 7}
# Enough to judge whether a figure is worth it.
LEAN_1 = {"SEEDS": (2, 16, 18), "TRIALS": 6, "BEST": 3, "EXPLAINED_DAYS": 30}
# Enough to see the direction and the evident relations, without being a measurement.
LEAN_2 = {"SEEDS": (1, 4, 17), "TRIALS": 20, "BEST": 5}
