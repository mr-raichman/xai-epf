"""The values chosen for the fits of the tree, the elastic net and the network.

Each one's ceiling and its patience, and what the code the tree's grid comes from fixes.
"""

# Trees at most of a fit with early stopping, so many that only the patience stops it:
# with the 1000 of the code of Kruse et al. (2022), fits that were still improving
# stopped there.
MOST_TREES = 50000

# Rounds without improving before stopping a fit: those of that code, which the search's
# grid goes with.
PATIENCE_TREES = 20

# What that code fixes at each point of the grid: the sample of rows is taken at each
# tree, and no leaf requires a minimum weight, so that the size of the leaves is decided
# by `min_child_samples` alone.
SUBSAMPLE_FREQ = 1
MIN_CHILD_WEIGHT = 0

# Ceiling of iterations of the coordinate descent: the default `MaxIter` of `lasso.m`,
# the tool with which Uniejewski et al. (2016) fit their lasso and each elastic net.
MAX_ITER = 100000

# Ceiling of epochs, so many that only the patience stops a fit: with the 1500 of the
# code of Marcjasz et al. (2023), a fit at 1e-5 that was still improving stopped there,
# and one at batch 256 made 41604.
EPOCHS = 100000

# Patience of the early stopping, that of that code, counted at its batch: at any batch,
# the network waits for the same updates of the weights.
PATIENCE_EPOCHS = 50
PATIENCE_BATCH = 32
