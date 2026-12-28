"""The tree's ceiling, its patience, what its source fixes, and the grid of its search.

The article of Trebbien et al. (2023) does not publish its search, and its code, which
carries it, is nowhere. The source is the code of two of its authors for another
problem, with LightGBM: that of Kruse, Schäfer and Witthaut (2022) for the activation of
the secondary reserve, `scripts/6_model_fit.py` of `johkruse/XAI-for-aFRR-activation`.
"""

# Trees at most of a fit, so many that only the patience stops it: with the 1000 of the
# source, fits that were still improving stopped there.
MOST_TREES = 50000

# Trees without improving before stopping a fit: those of the source, which the grid
# goes with.
PATIENCE = 20

# What the source fixes at each point of the grid: the sample of rows is taken at each
# tree, and no leaf requires a minimum weight, so that the size of the leaves is decided
# by `min_child_samples` alone.
SUBSAMPLE_FREQ = 1
MIN_CHILD_WEIGHT = 0

# The grid of the source, but the sample of rows 0.75 instead of its 0.9, which leaves
# out the rows a quarter at a time up to half.
GRID = {
    "num_leaves": (10, 30, 200, 900),
    "max_depth": (10, 5),
    "subsample": (1.0, 0.75, 0.5),
    "learning_rate": (0.001, 0.05, 0.01, 0.1),
    "min_child_samples": (50, 100, 500),
}
