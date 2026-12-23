"""The families that divide an rMAE, as their records say."""


def dividing(named, records, which):
    """Return the families of `named` whose record says they divide an rMAE.

    `which` is the rMAE, `"main"` or `"secondary"`, and `records` gives each one's
    record. That of a pass begun before the records said so divides none.
    """
    return [family for family in named if records[family].get("denominator") == which]
