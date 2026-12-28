"""The elastic net's ceiling, and the grid it is searched on."""

# Ceiling of iterations of the coordinate descent: the default `MaxIter` of `lasso.m`,
# the tool with which Uniejewski et al. (2016) fit their lasso and each elastic net.
MAX_ITER = 100000

# The shares of L1 in the penalty, those of Uniejewski et al. (2016).
MIXINGS = (0.25, 0.5, 0.75)

# The penalties of each mixing, a step each: 50 instead of the 34 of Uniejewski et al.
# (2016), a finer step for little cost.
STEPS = 50

# The smallest penalty over the largest: the default `LambdaRatio` of `lasso.m`.
RATIO = 1e-4
