"""How a fit of the tree stopped, by its patience or at its ceiling, said in a line."""


def _stopped(trees):
    """Return why a fit that keeps `trees` trees stops, and how many it makes.

    By `"ceiling"`, `MOST_TREES`, if with `PATIENCE_TREES` more trees it would pass it,
    and if not by `"patience"`.
    """
    from epf.run.hyperparameters import MOST_TREES, PATIENCE_TREES

    if trees + PATIENCE_TREES > MOST_TREES:
        return "ceiling", MOST_TREES
    return "patience", trees + PATIENCE_TREES


def said(trees):
    """Return how a fit that keeps `trees` trees stopped, in a line."""
    from epf.run.shared.stop_reasons import STOPPED

    why, grown = _stopped(trees)
    return f"{grown} arbres, el millor el {trees}; {STOPPED[why]}"
