"""The partition of a seed over the matrices of an information set."""


def partition(built, seed):
    """Torna la partició d'una seed sobre unes matrius, `built`, com `split.split`.

    Sense els seus dies suprimits, i amb el gap del seu information set.
    """
    from epf.run.shared.partition import split
    from epf.parameters import DEVELOPMENT

    return split.split(seed, DEVELOPMENT, built.deleted, built.information.gap)
