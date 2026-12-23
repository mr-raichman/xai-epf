"""What fitting any family at a seed and a configuration gives."""

import collections

# The prediction and the price of the test rows in the same order, what is saved of the
# explanation, the worst residual of the explanation against the prediction it explains,
# with the margin that falls to it, and, of the explained ones, the sums that are made
# again on the saved file. A comparison benchmark explains nothing and leaves the
# residual at zero, which its file saves too.
Fitted = collections.namedtuple(
    "Fitted",
    "predicted actual arrays gap tolerance stored",
    defaults=(0.0, None, None),
)
