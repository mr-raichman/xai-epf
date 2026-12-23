"""How a fit of the tree stopped, by its patience or at its ceiling of trees, said in a line."""


def _stopped(trees):
    """Torna per què s'atura un ajust que es queda `trees` arbres, i quants en fa.

    Per `"ceiling"`, `MOST_TREES`, si amb `PATIENCE_TREES` arbres més el passaria, i si
    no per `"patience"`.
    """
    from epf.models.hyperparameters import MOST_TREES, PATIENCE_TREES

    if trees + PATIENCE_TREES > MOST_TREES:
        return "ceiling", MOST_TREES
    return "patience", trees + PATIENCE_TREES


def said(trees):
    """Torna com s'ha aturat un ajust que es queda `trees` arbres, en una línia."""
    from epf.contract.record import STOPPED

    why, grown = _stopped(trees)
    return f"{grown} arbres, el millor el {trees}; {STOPPED[why]}"
