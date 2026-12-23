"""The date probe, the tree with a day counter.

It is a family of its own, fitted on the hourly matrix with the counter added. With a
shuffled partition, a held-out week lies between training weeks, and a model that knows
how to place a row in time can interpolate the period's level instead of reading it from
the input, the reason why Trebbien et al. (2023) take the CO2 out of it: the share of
the attribution the counter takes, and what it takes off the error, say how much it does
so. It is fitted with the best configuration of each seed of the tree's search, so that
only the counter sets it apart from the tree it is compared with.
"""

from epf.run import lightgbm_name
from epf.run.lightgbm_plan import FAMILIES as TREE

# Name of the family.
_NAME = "date_probe"

# The column of the date probe's counter, the days since the first of the period.
_DAY_COUNTER = "day_counter"

# The family, as a pass plans it: the tree's numbers, and the best configuration of each
# seed of the tree's search; the column of its counter; and that, unlike the tree, it is
# not interpreted.
FAMILIES = {
    _NAME: TREE[lightgbm_name.NAME]
    | {
        "kept": 1,
        "searched_as": lightgbm_name.NAME,
        "counter": _DAY_COUNTER,
        "interpreted": False,
    }
}


def train(family, folder, seed, configuration, explained_days, built):
    """Fit, check, score and save a configuration of a seed's plan.

    `explained_days` are the test days that are explained, all with `None`, and `built`
    the pass's matrices. It returns how the fit stopped, as the tree's does.
    """
    import numpy as np
    import pandas as pd

    from epf.parameters import DEVELOPMENT
    from epf.run.attribution import fitted
    from epf.run.shared import partition
    from epf.run.shared.priced import priced
    from epf.run.shared.record import save_model
    from epf.run.stop import said
    from epf.shared.family_folders import family_files
    from epf.shared.groups.column_group import group
    from epf.shared.groups.seriesless_groups import DATE

    rows, y = built.hourly
    counter = (rows.index - pd.Timestamp(DEVELOPMENT[0])).days
    X = rows.assign(**{_DAY_COUNTER: counter.to_numpy()})
    groups = np.array(
        [
            DATE if column == _DAY_COUNTER else group(column, built.information)
            for column in X.columns
        ]
    )
    parts = partition.partition(built, seed)
    explained = parts.test if explained_days is None else parts.test[:explained_days]
    rank = configuration["rank"]
    found = fitted(
        X,
        y,
        groups,
        parts,
        explained,
        seed,
        configuration["numbers"],
        with_interactions=False,
    )
    found = priced(found, built, parts.test)
    path = folder / family_files.MODEL.format(seed=seed, rank=rank)
    save_model(path, parts, explained, found, rank)
    return said(int(found.arrays["trees"]))
