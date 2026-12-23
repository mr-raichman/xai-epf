"""The contribution of each group of columns to each row, the sum of its columns'."""


def of_group(values, groups, name):
    """Return the contribution of the group `name` to each row.

    `values` is what `contributions` returns of a fitted model, and `groups` the group
    of each of its columns.
    """
    return values[:, groups == name].sum(axis=1)


def by_group(values, groups):
    """Return the groups in the order of `ordered`, and the contribution of each one.

    It is that of `of_group`, `(rows, groups)`.
    """
    import numpy as np

    from epf.shared.shared.saved_explanations.group_order import ordered

    names = ordered(dict.fromkeys(groups))
    return names, np.stack([of_group(values, groups, name) for name in names], axis=1)
