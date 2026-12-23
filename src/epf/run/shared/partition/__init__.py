"""The partition of a seed over the matrices of an information set."""


def partition(built, seed):
    """Return the partition of a seed over some matrices, `built`, as `split.split`.

    Without its deleted days, and with the gap of its information set.
    """
    from epf.run.shared.partition import split
    from epf.parameters import DEVELOPMENT

    return split.split(seed, DEVELOPMENT, built.deleted, built.information.gap)
