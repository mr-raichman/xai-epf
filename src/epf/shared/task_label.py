"""What tells a task of a pass from every other: its family, seed, kind and number.

The kind is `trial` or `fit`, and the number the trial's or the rank of the fit's
configuration.
"""

type TaskLabel = tuple[str, int, str, int]
